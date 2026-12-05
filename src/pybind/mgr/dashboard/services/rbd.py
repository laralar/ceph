# -*- coding: utf-8 -*-
# pylint: disable=unused-argument
import errno
import logging
import math
import struct
import threading
import time
from enum import IntEnum

import cherrypy
import rados
import rbd

from .. import mgr
from ..exceptions import DashboardException
from ..plugins.ttl_cache import ttl_cache, ttl_cache_invalidator
from ._paginate import ListPaginator
from .ceph_service import CephService, SendCommandError

try:
    from typing import Dict, List, Optional
except ImportError:
    pass  # For typing only


RBD_FEATURES_NAME_MAPPING = {
    rbd.RBD_FEATURE_LAYERING: "layering",
    rbd.RBD_FEATURE_STRIPINGV2: "striping",
    rbd.RBD_FEATURE_EXCLUSIVE_LOCK: "exclusive-lock",
    rbd.RBD_FEATURE_OBJECT_MAP: "object-map",
    rbd.RBD_FEATURE_FAST_DIFF: "fast-diff",
    rbd.RBD_FEATURE_DEEP_FLATTEN: "deep-flatten",
    rbd.RBD_FEATURE_JOURNALING: "journaling",
    rbd.RBD_FEATURE_DATA_POOL: "data-pool",
    rbd.RBD_FEATURE_OPERATIONS: "operations",
}

logger = logging.getLogger(__name__)

RBD_IMAGE_REFS_CACHE_REFERENCE = 'rbd_image_refs'
GET_IOCTX_CACHE = 'get_ioctx'
POOL_NAMESPACES_CACHE = 'pool_namespaces'


class MIRROR_IMAGE_MODE(IntEnum):
    journal = rbd.RBD_MIRROR_IMAGE_MODE_JOURNAL
    snapshot = rbd.RBD_MIRROR_IMAGE_MODE_SNAPSHOT


def _rbd_support_command(prefix: str, **kwargs):
    # Go through the rbd_support CLI commands rather than calling the
    # module's methods with mgr.remote(): the commands are a stable
    # interface across releases, and a non-zero return code (e.g. EAGAIN
    # while rbd_support is still starting up) is raised here instead of
    # being handed back in a tuple that the callers never checked.
    try:
        return CephService.send_command('mon', prefix, **kwargs)
    except SendCommandError as e:
        raise DashboardException(e, component='rbd_support')


def format_bitmask(features):
    """
    Formats the bitmask:

    @DISABLEDOCTEST: >>> format_bitmask(45)
    ['deep-flatten', 'exclusive-lock', 'layering', 'object-map']
    """
    names = [val for key, val in RBD_FEATURES_NAME_MAPPING.items()
             if key & features == key]
    return sorted(names)


def format_features(features):
    """
    Converts the features list to bitmask:

    @DISABLEDOCTEST: >>> format_features(['deep-flatten', 'exclusive-lock',
        'layering', 'object-map'])
    45

    @DISABLEDOCTEST: >>> format_features(None) is None
    True

    @DISABLEDOCTEST: >>> format_features('deep-flatten, exclusive-lock')
    32
    """
    if isinstance(features, str):
        features = features.split(',')

    if not isinstance(features, list):
        return None

    res = 0
    for key, value in RBD_FEATURES_NAME_MAPPING.items():
        if value in features:
            res = key | res
    return res


def _sort_features(features, enable=True):
    """
    Sorts image features according to feature dependencies:

    object-map depends on exclusive-lock
    journaling depends on exclusive-lock
    fast-diff depends on object-map
    """
    ORDER = ['exclusive-lock', 'journaling', 'object-map', 'fast-diff']  # noqa: N806

    def key_func(feat):
        try:
            return ORDER.index(feat)
        except ValueError:
            return id(feat)

    features.sort(key=key_func, reverse=not enable)


def get_image_spec(pool_name, namespace, rbd_name):
    namespace = '{}/'.format(namespace) if namespace else ''
    return '{}/{}{}'.format(pool_name, namespace, rbd_name)


def get_pool_schedule_spec(pool_name, namespace):
    """Build the schedule level_spec for pool-level schedule (rbd_support format)."""
    if namespace:
        return '{}/{}/'.format(pool_name, namespace)
    return '{}/'.format(pool_name)


def parse_image_spec(image_spec):
    namespace_spec, image_name = image_spec.rsplit('/', 1)
    if '/' in namespace_spec:
        pool_name, namespace = namespace_spec.rsplit('/', 1)
    else:
        pool_name, namespace = namespace_spec, None
    return pool_name, namespace, image_name


def rbd_call(pool_name, namespace, func, *args, **kwargs):
    with mgr.rados.open_ioctx(pool_name) as ioctx:
        ioctx.set_namespace(namespace if namespace is not None else '')
        return func(ioctx, *args, **kwargs)


def rbd_image_call(pool_name, namespace, image_name, func, *args, **kwargs):
    def _ioctx_func(ioctx, image_name, func, *args, **kwargs):
        with rbd.Image(ioctx, image_name) as img:
            return func(ioctx, img, *args, **kwargs)

    return rbd_call(pool_name, namespace, _ioctx_func, image_name, func, *args, **kwargs)


class RbdConfiguration(object):
    _rbd = rbd.RBD()

    def __init__(self, pool_name: str = '', namespace: str = '', image_name: str = '',
                 pool_ioctx: Optional[rados.Ioctx] = None, image_ioctx: Optional[rbd.Image] = None):
        assert bool(pool_name) != bool(pool_ioctx)  # xor
        self._pool_name = pool_name
        self._namespace = namespace if namespace is not None else ''
        self._image_name = image_name
        self._pool_ioctx = pool_ioctx
        self._image_ioctx = image_ioctx

    @staticmethod
    def _ensure_prefix(option):
        # type: (str) -> str
        return option if option.startswith('conf_') else 'conf_' + option

    def list(self):
        # type: () -> List[dict]
        def _list(ioctx):
            if self._image_name:  # image config
                try:
                    # No need to open the context of the image again
                    # if we already did open it.
                    if self._image_ioctx:
                        result = self._image_ioctx.config_list()
                    else:
                        with rbd.Image(ioctx, self._image_name) as image:
                            result = image.config_list()
                except rbd.ImageNotFound:
                    result = []
            else:  # pool config
                pg_status = list(CephService.get_pool_pg_status(self._pool_name).keys())
                if len(pg_status) == 1 and 'incomplete' in pg_status[0]:
                    # If config_list would be called with ioctx if it's a bad pool,
                    # the dashboard would stop working, waiting for the response
                    # that would not happen.
                    #
                    # This is only a workaround for https://tracker.ceph.com/issues/43771 which
                    # already got rejected as not worth the effort.
                    #
                    # Are more complete workaround for the dashboard will be implemented with
                    # https://tracker.ceph.com/issues/44224
                    #
                    # @TODO: If #44224 is addressed remove this workaround
                    return []
                result = self._rbd.config_list(ioctx)
            return list(result)

        if self._pool_name:
            ioctx = mgr.rados.open_ioctx(self._pool_name)
            ioctx.set_namespace(self._namespace)
        else:
            ioctx = self._pool_ioctx

        return _list(ioctx)

    def get(self, option_name):
        # type: (str) -> str
        option_name = self._ensure_prefix(option_name)
        with mgr.rados.open_ioctx(self._pool_name) as pool_ioctx:
            pool_ioctx.set_namespace(self._namespace)
            if self._image_name:
                with rbd.Image(pool_ioctx, self._image_name) as image:
                    return image.metadata_get(option_name)
            return self._rbd.pool_metadata_get(pool_ioctx, option_name)

    def set(self, option_name, option_value):
        # type: (str, str) -> None

        option_value = str(option_value)
        option_name = self._ensure_prefix(option_name)

        pool_ioctx = self._pool_ioctx
        if self._pool_name:  # open ioctx
            pool_ioctx = mgr.rados.open_ioctx(self._pool_name)
            pool_ioctx.__enter__()  # type: ignore
            pool_ioctx.set_namespace(self._namespace)  # type: ignore

        image_ioctx = self._image_ioctx
        if self._image_name:
            image_ioctx = rbd.Image(pool_ioctx, self._image_name)
            image_ioctx.__enter__()  # type: ignore

        if image_ioctx:
            image_ioctx.metadata_set(option_name, option_value)  # type: ignore
        else:
            self._rbd.pool_metadata_set(pool_ioctx, option_name, option_value)

        if self._image_name:  # Name provided, so we opened it and now have to close it
            image_ioctx.__exit__(None, None, None)  # type: ignore
        if self._pool_name:
            pool_ioctx.__exit__(None, None, None)  # type: ignore

    def remove(self, option_name):
        """
        Removes an option by name. Will not raise an error, if the option hasn't been found.
        :type option_name str

        """
        def _remove(ioctx):
            try:
                if self._image_name:
                    with rbd.Image(ioctx, self._image_name) as image:
                        image.metadata_remove(option_name)
                else:
                    self._rbd.pool_metadata_remove(ioctx, option_name)
            except KeyError:
                pass

        option_name = self._ensure_prefix(option_name)

        if self._pool_name:
            with mgr.rados.open_ioctx(self._pool_name) as pool_ioctx:
                pool_ioctx.set_namespace(self._namespace)
                _remove(pool_ioctx)
        else:
            _remove(self._pool_ioctx)

    def set_configuration(self, configuration):
        if configuration:
            for option_name, option_value in configuration.items():
                if option_value is not None:
                    self.set(option_name, option_value)
                else:
                    self.remove(option_name)


# ---- RBD disk usage from the object maps -------------------------------------------------------
#
# The stock code reports "Usage" by calling image.diff_iterate() with a *Python* callback for
# every allocated object of every image on the page: 5-9 million callbacks (40-70 s, and hours
# while another thread keeps the GIL busy) for one 30-40 TiB volume. The numbers it adds up are
# already in the image's object maps, so this reads those maps (one rados call each, a few
# big-int operations) and folds them exactly like librbd's object_map::DiffRequest does for
# diff_iterate(whole_object=True), then sums bytes the way the callback did.
#
# What it cannot reproduce exactly it leaves out: the usage keys stay unset and the table shows
# "-". That is: a clone (the walk also counts the parent's data), striping v2, an object map
# flagged invalid (librbd would then list_snaps every object on the OSDs), a resize between
# snapshots, too many or too large maps, an exhausted time budget. It never falls back to the
# walk.
RBD_USAGE_MAX_MAP_BYTES = 8 * 1024 * 1024       # one map: 8 MiB = 32 M objects = 128 TiB
RBD_USAGE_MAX_TOTAL_BYTES = 32 * 1024 * 1024    # all the maps of one image together
RBD_USAGE_MAX_SNAPSHOTS = 16
RBD_USAGE_TIME_BUDGET = 5.0                     # seconds per image
RBD_USAGE_MAX_CONCURRENT = 4                    # images computed at the same time per process
_RBD_USAGE_SLOTS = threading.BoundedSemaphore(RBD_USAGE_MAX_CONCURRENT)
_RBD_USAGE_REPORTED = {}                        # (image spec, reason) already logged


class _UsageUnavailable(Exception):
    pass


def _omap_oid(image_id, snap_id=None):
    # librbd ObjectMap<>::object_map_name()
    return 'rbd_object_map.' + image_id + ('' if snap_id is None else '.%016x' % snap_id)


def _omap_mask(nobj):
    """Bit 0 of each of the first `nobj` 2-bit fields (object 0 is the top two bits of byte 0)."""
    mask = bytearray(b'\x55' * ((nobj + 3) // 4))
    if nobj % 4:
        mask[-1] &= (0xFF << (8 - 2 * (nobj % 4))) & 0xFF
    return int.from_bytes(mask, 'big')


def _omap_planes(ioctx, oid, nobj, mask):
    """cls rbd object_map_load -> (lo, hi): bit 0 and bit 1 of every object's state as big ints
    on the bit positions of `mask`. States: 0 nonexistent, 1 exists, 2 pending, 3 exists-clean."""
    nbytes = (nobj + 3) // 4
    # reply: u32 14 | u8 1 | u8 1 | u32 8 | u64 nobjects | data | u32 footer length (0)
    # = 22 bytes + data
    _, raw = ioctx.execute(oid, 'rbd', 'object_map_load', b'', length=22 + nbytes + 64)
    hdr_len, version, compat, size_len, size = struct.unpack_from('<IBBIQ', raw, 0)
    if ((hdr_len, version, compat, size_len) != (14, 1, 1, 8) or size != nobj
            or len(raw) < 18 + nbytes):
        raise _UsageUnavailable('unexpected layout of %s' % oid)
    bits = int.from_bytes(raw[18:18 + nbytes], 'big')
    return bits & mask, (bits >> 1) & mask


def _omap_fold(maps, mask):
    """librbd object_map::DiffRequest::process_object_map() for diff_iterate, bit-sliced. `maps`
    are the planes of the start snapshot, of every snapshot in between (any namespace) and of the
    end version, in that order. Returns the mask of the objects diff_iterate reports with
    exists=true. Diff state per object is (d1, d0): 00 hole, 01 data, 10 hole-updated, 11
    data-updated; the start snapshot's pending objects start as data-updated."""
    lo, hi = maps[0]
    d0, d1 = lo | hi, hi & (lo ^ mask)
    for i in range(1, len(maps)):
        lo, hi = maps[i]
        end = mask if i == len(maps) - 1 else 0
        live = lo | hi              # not nonexistent
        clean = lo & hi             # exists-clean
        d0, d1 = (live & (end | d0 | d1),
                  d1 | ((d1 ^ mask) & ((d0 & (clean ^ mask)) | ((d0 ^ mask) & live & end))))
    return d0 & d1


def _omap_bytes(objects, nobj, obj_size, size):
    """What the stock callback adds up: whole objects, the last one cut at the end of the image."""
    used = objects.bit_count() * obj_size
    if size % obj_size and nobj and (objects >> (6 - 2 * ((nobj - 1) % 4))) & 1:
        used -= obj_size - size % obj_size
    return used


def _object_map_usage(ioctx, img, stat):
    """(total, HEAD, {user snapshot id: bytes}) as RbdService._rbd_disk_usage() computes them, or
    raises _UsageUnavailable."""
    size, obj_size = stat['size'], stat['obj_size']
    if stat['parent'] is not None:
        raise _UsageUnavailable('clone: the walk also counts the parent data')
    if stat['stripe_count'] != 1 or stat['stripe_unit'] != obj_size:
        raise _UsageUnavailable('striping v2')
    nobj = (size + obj_size - 1) // obj_size
    map_bytes = 22 + (nobj + 3) // 4
    if map_bytes > RBD_USAGE_MAX_MAP_BYTES:
        raise _UsageUnavailable('object map of %d bytes' % map_bytes)
    mask = _omap_mask(nobj)
    deadline = time.monotonic() + RBD_USAGE_TIME_BUDGET

    def planes(snap_id, required=True):
        if time.monotonic() > deadline:
            raise _UsageUnavailable('time budget of %.0f s used up' % RBD_USAGE_TIME_BUDGET)
        try:
            if snap_id is None:
                img.set_snap(None)
            else:
                img.set_snap_by_id(snap_id)
        except rbd.ImageNotFound:
            if required:
                raise _UsageUnavailable('snapshot %s vanished' % snap_id)
            return None
        if img.flags() & (rbd.RBD_FLAG_OBJECT_MAP_INVALID | rbd.RBD_FLAG_FAST_DIFF_INVALID):
            raise _UsageUnavailable('object map flagged invalid')
        oid = _omap_oid(stat['id'], snap_id)
        try:
            return _omap_planes(ioctx, oid, nobj, mask)
        except rados.ObjectNotFound:
            if required:
                raise _UsageUnavailable('%s is missing' % oid)
            return None             # librbd ignores a missing intermediate map as well

    user = sorted((s for s in stat['snapshots']
                   if s['namespace'] == rbd.RBD_SNAP_NAMESPACE_TYPE_USER),
                  key=lambda s: s['id'])
    if not user:
        # no user snapshot: the walk starts at the beginning of time, only the HEAD map counts
        lo, hi = planes(None)
        head = _omap_bytes(lo | hi, nobj, obj_size, size)
        return head, head, {}

    # librbd folds every snapshot between two diffed versions, whatever its namespace
    # (trash included)
    snaps = sorted(img.list_snaps(), key=lambda s: s['id'])
    if len(snaps) > RBD_USAGE_MAX_SNAPSHOTS or any(s['size'] != size for s in snaps):
        raise _UsageUnavailable('%d snapshots, or the image was resized' % len(snaps))
    if (len(snaps) + 1) * map_bytes > RBD_USAGE_MAX_TOTAL_BYTES:
        raise _UsageUnavailable('the object maps of %d snapshots are too large' % len(snaps))
    per_snap = {}
    head = 0
    prev, prev_id = None, 0
    for cur_id in [s['id'] for s in user] + [None]:         # None: HEAD
        cur = planes(cur_id)
        if prev is None:
            objects = cur[0] | cur[1]       # from the beginning of time only the end counts
        else:
            between = [planes(s['id'], False) for s in snaps
                       if prev_id < s['id'] and (cur_id is None or s['id'] < cur_id)]
            objects = _omap_fold([prev] + [m for m in between if m] + [cur], mask)
        used = _omap_bytes(objects, nobj, obj_size, size)
        if cur_id is None:
            head = used
        else:
            per_snap[cur_id] = used
        prev, prev_id = cur, cur_id
    return head + sum(per_snap.values()), head, per_snap


def _rbd_usage_report(stat, exc):
    reason = (str(exc) if isinstance(exc, _UsageUnavailable)
              else '%s: %s' % (type(exc).__name__, exc))
    spec = get_image_spec(stat['pool_name'], stat['namespace'], stat['name'])
    if (spec, reason) in _RBD_USAGE_REPORTED:
        return
    if len(_RBD_USAGE_REPORTED) >= 1024:
        _RBD_USAGE_REPORTED.clear()
    _RBD_USAGE_REPORTED[(spec, reason)] = True
    log = logger.info if isinstance(exc, _UsageUnavailable) else logger.warning
    log('RBD usage of %s not shown: %s', spec, reason)


class RbdService(object):
    _rbd_inst = rbd.RBD()
    # set of image features that can be enable on existing images
    ALLOW_ENABLE_FEATURES = {"exclusive-lock", "object-map", "fast-diff", "journaling"}

    # set of image features that can be disabled on existing images
    ALLOW_DISABLE_FEATURES = {"exclusive-lock", "object-map", "fast-diff", "deep-flatten",
                              "journaling"}

    @classmethod
    def _rbd_disk_usage(cls, image, snaps, whole_object=True):
        class DUCallback(object):
            def __init__(self):
                self.used_size = 0

            def __call__(self, offset, length, exists):
                if exists:
                    self.used_size += length

        snap_map = {}
        prev_snap = None
        total_used_size = 0
        for _, size, name in snaps:
            try:
                image.set_snap(name)
            except rbd.ImageNotFound:
                continue
            du_callb = DUCallback()
            image.diff_iterate(0, size, prev_snap, du_callb,
                               whole_object=whole_object)
            snap_map[name] = du_callb.used_size
            total_used_size += du_callb.used_size
            prev_snap = name

        return total_used_size, snap_map

    @classmethod
    def _rbd_usage(cls, ioctx, img, stat):
        """Sets total_disk_usage, disk_usage (HEAD) and the user snapshots' disk_usage from the
        object maps, or leaves them unset (the table shows "-") when that cannot be done exactly.
        Never walks the image."""
        try:
            if not _RBD_USAGE_SLOTS.acquire(timeout=RBD_USAGE_TIME_BUDGET):
                raise _UsageUnavailable(
                    '%d usage computations already running' % RBD_USAGE_MAX_CONCURRENT)
            try:
                total, head, per_snap = _object_map_usage(ioctx, img, stat)
            finally:
                _RBD_USAGE_SLOTS.release()
        except Exception as e:  # pylint: disable=broad-except
            _rbd_usage_report(stat, e)
        else:
            stat['total_disk_usage'] = total
            stat['disk_usage'] = head
            for snap in stat['snapshots']:
                if snap['id'] in per_snap:
                    snap['disk_usage'] = per_snap[snap['id']]
        finally:
            img.set_snap(None)      # like the walk, leave the image at HEAD

    @classmethod
    def _rbd_image(cls, ioctx, pool_name, namespace, image_name,  # pylint: disable=R0912
                   omit_usage=False):
        with rbd.Image(ioctx, image_name) as img:
            stat = img.stat()
            mirror_info = img.mirror_image_get_info()
            mirror_mode = None
            if mirror_info['state'] != rbd.RBD_MIRROR_IMAGE_DISABLED:
                mirror_mode = img.mirror_image_get_mode()
            else:
                stat['mirror_mode'] = 'Disabled'

            if mirror_mode == rbd.RBD_MIRROR_IMAGE_MODE_JOURNAL:
                stat['mirror_mode'] = 'journal'
            elif mirror_mode == rbd.RBD_MIRROR_IMAGE_MODE_SNAPSHOT:
                stat['mirror_mode'] = 'snapshot'
                image_schedule_spec = get_image_spec(pool_name, namespace, image_name)
                image_schedule_info = RbdMirroringService.get_snapshot_schedule_info(
                    image_schedule_spec)

                if image_schedule_info and len(image_schedule_info) > 0:
                    schedule = image_schedule_info[0]
                    schedule['inherited'] = None
                    stat['schedule_info'] = schedule
                else:
                    image_schedule_time = RbdMirroringService.get_schedule_time_for_image(
                        image_schedule_spec)

                    pool_schedule_spec = f"{pool_name}/"
                    pool_interval = RbdMirroringService.get_schedule_interval(
                        pool_schedule_spec)

                    if pool_interval:
                        stat['schedule_info'] = {
                            'name': pool_schedule_spec,
                            'schedule_interval': pool_interval,
                            'schedule_time': image_schedule_time,
                            'inherited': 'pool'
                        }
                    else:
                        cluster_interval = RbdMirroringService.get_schedule_interval('')
                        if cluster_interval:
                            stat['schedule_info'] = {
                                'name': '',
                                'schedule_interval': cluster_interval,
                                'schedule_time': image_schedule_time,
                                'inherited': 'cluster'
                            }

            stat['name'] = image_name

            stat['primary'] = None
            if mirror_info['state'] == rbd.RBD_MIRROR_IMAGE_ENABLED:
                stat['primary'] = mirror_info['primary']

            if img.old_format():
                stat['unique_id'] = get_image_spec(pool_name, namespace, stat['block_name_prefix'])
                stat['id'] = stat['unique_id']
                stat['image_format'] = 1
            else:
                stat['unique_id'] = get_image_spec(pool_name, namespace, img.id())
                stat['id'] = img.id()
                stat['image_format'] = 2

            stat['pool_name'] = pool_name
            stat['namespace'] = namespace
            features = img.features()
            stat['features'] = features
            stat['features_name'] = format_bitmask(features)

            # the following keys are deprecated
            del stat['parent_pool']
            del stat['parent_name']

            stat['timestamp'] = img.create_timestamp().isoformat()

            stat['stripe_count'] = img.stripe_count()
            stat['stripe_unit'] = img.stripe_unit()

            data_pool_name = CephService.get_pool_name_from_id(
                img.data_pool_id())
            if data_pool_name == pool_name:
                data_pool_name = None
            stat['data_pool'] = data_pool_name

            stat['parent'] = cls._rbd_image_stat_parent(img)

            # snapshots
            stat['snapshots'] = []
            for snap in img.list_snaps():
                # Skip trash snapshots (cloned-and-then-deleted format v2 snapshots)
                if snap['namespace'] == rbd.RBD_SNAP_NAMESPACE_TYPE_TRASH:
                    continue

                if mirror_mode:
                    snap['mirror_mode'] = mirror_mode

                snap['timestamp'] = img.get_snap_timestamp(snap['id']).isoformat()

                snap['is_protected'] = None
                if snap['namespace'] == rbd.RBD_SNAP_NAMESPACE_TYPE_USER:
                    snap['is_protected'] = img.is_protected_snap(snap['name'])
                snap['used_bytes'] = None
                snap['children'] = []

                if mirror_mode != rbd.RBD_MIRROR_IMAGE_MODE_SNAPSHOT:
                    img.set_snap(snap['name'])
                    for child_pool_name, child_image_name in img.list_children():
                        snap['children'].append({
                            'pool_name': child_pool_name,
                            'image_name': child_image_name
                        })
                stat['snapshots'].append(snap)

            # disk usage
            if not omit_usage and 'fast-diff' in stat['features_name']:
                cls._rbd_usage(ioctx, img, stat)
            else:
                stat['total_disk_usage'] = None
                stat['disk_usage'] = None

            stat['configuration'] = RbdConfiguration(
                pool_ioctx=ioctx, image_name=image_name, image_ioctx=img).list()

            stat['metadata'] = RbdImageMetadataService(img).list()

            return stat

    @classmethod
    def _rbd_image_stat_parent(cls, img):
        stat_parent = None
        try:
            stat_parent = img.get_parent_image_spec()
        except rbd.ImageNotFound:
            # no parent image
            stat_parent = None
        return stat_parent

    @classmethod
    @ttl_cache(10, label=GET_IOCTX_CACHE)
    def get_ioctx(cls, pool_name, namespace=''):
        ioctx = mgr.rados.open_ioctx(pool_name)
        ioctx.set_namespace(namespace)
        return ioctx

    @classmethod
    @ttl_cache(30, label=RBD_IMAGE_REFS_CACHE_REFERENCE)
    def _rbd_image_refs(cls, pool_name, namespace=''):
        # We add and set the namespace here so that we cache by ioctx and namespace.
        images = []
        ioctx = cls.get_ioctx(pool_name, namespace)
        images = cls._rbd_inst.list2(ioctx)
        return images

    @classmethod
    @ttl_cache(30, label=POOL_NAMESPACES_CACHE)
    def _pool_namespaces(cls, pool_name, namespace=None):
        namespaces = []
        if namespace:
            namespaces = [namespace]
        else:
            ioctx = cls.get_ioctx(pool_name, namespace=rados.LIBRADOS_ALL_NSPACES)
            namespaces = cls._rbd_inst.namespace_list(ioctx)
            # images without namespace
            namespaces.append('')
        return namespaces

    @classmethod
    def _rbd_image_stat(cls, ioctx, pool_name, namespace, image_name):
        return cls._rbd_image(ioctx, pool_name, namespace, image_name)

    @classmethod
    def _rbd_image_stat_removing(cls, ioctx, pool_name, namespace, image_id):
        img = cls._rbd_inst.trash_get(ioctx, image_id)
        img_spec = get_image_spec(pool_name, namespace, image_id)

        if img['source'] == 'REMOVING':
            img['unique_id'] = img_spec
            img['pool_name'] = pool_name
            img['namespace'] = namespace
            img['deletion_time'] = img['deletion_time'].isoformat()
            img['deferment_end_time'] = img['deferment_end_time'].isoformat()
            return img
        raise rbd.ImageNotFound('No image {} in status `REMOVING` found.'.format(img_spec),
                                errno=errno.ENOENT)

    @classmethod
    def _rbd_pool_image_refs(cls, pool_names: List[str], namespace: Optional[str] = None):
        joint_refs = []
        for pool in pool_names:
            for current_namespace in cls._pool_namespaces(pool, namespace=namespace):
                image_refs = cls._rbd_image_refs(pool, current_namespace)
                for image in image_refs:
                    image['namespace'] = current_namespace
                    image['pool_name'] = pool
                    joint_refs.append(image)
        return joint_refs

    @classmethod
    def rbd_pool_list(cls, pool_names: List[str], namespace: Optional[str] = None, offset: int = 0,
                      limit: int = 5, search: str = '', sort: str = ''):
        image_refs = cls._rbd_pool_image_refs(pool_names, namespace)
        params = ['name', 'pool_name', 'namespace']
        paginator = ListPaginator(offset, limit, sort, search, image_refs,
                                  searchable_params=params, sortable_params=params,
                                  default_sort='+name')

        result = []
        for image_ref in paginator.list():
            with mgr.rados.open_ioctx(image_ref['pool_name']) as ioctx:
                ioctx.set_namespace(image_ref['namespace'])
                # Check if the RBD has been deleted partially. This happens for example if
                # the deletion process of the RBD has been started and was interrupted.

                try:
                    stat = cls._rbd_image_stat(
                        ioctx, image_ref['pool_name'], image_ref['namespace'], image_ref['name'])
                except rbd.ImageNotFound:
                    try:
                        stat = cls._rbd_image_stat_removing(
                            ioctx, image_ref['pool_name'], image_ref['namespace'], image_ref['id'])
                    except rbd.ImageNotFound:
                        continue
                result.append(stat)
        return result, paginator.get_count()

    @classmethod
    def get_image(cls, image_spec, omit_usage=False):
        pool_name, namespace, image_name = parse_image_spec(image_spec)
        ioctx = mgr.rados.open_ioctx(pool_name)
        if namespace:
            ioctx.set_namespace(namespace)
        try:
            return cls._rbd_image(ioctx, pool_name, namespace, image_name, omit_usage)
        except rbd.ImageNotFound:
            raise cherrypy.HTTPError(404, 'Image not found')

    @classmethod
    @ttl_cache_invalidator(RBD_IMAGE_REFS_CACHE_REFERENCE)
    def create(cls, name, pool_name, size, namespace=None,
               obj_size=None, features=None, stripe_unit=None, stripe_count=None,
               data_pool=None, configuration=None, metadata=None):
        size = int(size)

        def _create(ioctx):
            rbd_inst = cls._rbd_inst

            # Set order
            l_order = None
            if obj_size and obj_size > 0:
                l_order = int(round(math.log(float(obj_size), 2)))

            # Set features
            feature_bitmask = format_features(features)

            rbd_inst.create(ioctx, name, size, order=l_order, old_format=False,
                            features=feature_bitmask, stripe_unit=stripe_unit,
                            stripe_count=stripe_count, data_pool=data_pool)
            RbdConfiguration(pool_ioctx=ioctx, namespace=namespace,
                             image_name=name).set_configuration(configuration)
            if metadata:
                with rbd.Image(ioctx, name) as image:
                    RbdImageMetadataService(image).set_metadata(metadata)
        rbd_call(pool_name, namespace, _create)

    @classmethod
    @ttl_cache_invalidator(RBD_IMAGE_REFS_CACHE_REFERENCE)
    def set(cls, image_spec, name=None, size=None, features=None,
            configuration=None, metadata=None, enable_mirror=None, primary=None,
            force=False, resync=False, mirror_mode=None, image_mirror_mode=None,
            schedule_interval='', remove_scheduling=False, schedule_level=None):
        # pylint: disable=too-many-branches
        pool_name, namespace, image_name = parse_image_spec(image_spec)

        if schedule_level is not None and schedule_level not in ('image', 'pool', 'cluster'):
            raise DashboardException(
                msg='schedule_level must be one of: image, pool, cluster',
                code='invalid_schedule_level',
                component='rbd')
        effective_schedule_level = schedule_level if schedule_level else 'image'

        def _edit(ioctx, image):
            rbd_inst = cls._rbd_inst
            # check rename image
            if name and name != image_name:
                rbd_inst.rename(ioctx, image_name, name)

            # check resize
            if size and size != image.size():
                image.resize(size)

            if image_mirror_mode is not None and mirror_mode is not None:
                if image_mirror_mode != mirror_mode:
                    RbdMirroringService.disable_image(image_name, pool_name, namespace)

            mirror_image_info = image.mirror_image_get_info()
            if (enable_mirror is True
                    and mirror_image_info['state'] == rbd.RBD_MIRROR_IMAGE_DISABLED):
                RbdMirroringService.enable_image(
                    image_name, pool_name, namespace,
                    MIRROR_IMAGE_MODE[mirror_mode]
                )
            elif (enable_mirror is False
                    and mirror_image_info['state'] == rbd.RBD_MIRROR_IMAGE_ENABLED):
                RbdMirroringService.disable_image(
                    image_name, pool_name, namespace
                )

            # check enable/disable features
            if features is not None:
                curr_features = format_bitmask(image.features())
                # check disabled features
                _sort_features(curr_features, enable=False)
                for feature in curr_features:
                    if (feature not in features
                       and feature in cls.ALLOW_DISABLE_FEATURES
                       and feature in format_bitmask(image.features())):
                        f_bitmask = format_features([feature])
                        image.update_features(f_bitmask, False)
                # check enabled features
                _sort_features(features)
                for feature in features:
                    if (feature not in curr_features
                       and feature in cls.ALLOW_ENABLE_FEATURES
                       and feature not in format_bitmask(image.features())):
                        f_bitmask = format_features([feature])
                        image.update_features(f_bitmask, True)

            RbdConfiguration(pool_ioctx=ioctx, image_name=image_name).set_configuration(
                configuration)
            if metadata:
                RbdImageMetadataService(image).set_metadata(metadata)

            if primary and not mirror_image_info['primary']:
                RbdMirroringService.promote_image(
                    image_name, pool_name, namespace, force)
            elif primary is False and mirror_image_info['primary']:
                RbdMirroringService.demote_image(
                    image_name, pool_name, namespace)

            if resync:
                RbdMirroringService.resync_image(image_name, pool_name, namespace)

            current_image_name = name if name else image_name
            image_schedule_spec = get_image_spec(pool_name, namespace, current_image_name)
            pool_schedule_spec = get_pool_schedule_spec(pool_name, namespace)

            if remove_scheduling:
                if effective_schedule_level == 'image':
                    RbdMirroringService.snapshot_schedule_remove(image_schedule_spec)
                elif effective_schedule_level == 'pool':
                    RbdMirroringService.snapshot_schedule_remove(pool_schedule_spec)
                else:
                    RbdMirroringService.snapshot_schedule_remove('')

            if schedule_interval:
                if effective_schedule_level == 'image':
                    RbdMirroringService.snapshot_schedule_add(
                        image_schedule_spec, schedule_interval)
                elif effective_schedule_level == 'pool':
                    RbdMirroringService.snapshot_schedule_remove(image_schedule_spec)
                    RbdMirroringService.snapshot_schedule_add(
                        pool_schedule_spec, schedule_interval)
                else:
                    RbdMirroringService.snapshot_schedule_remove(image_schedule_spec)
                    RbdMirroringService.snapshot_schedule_remove(pool_schedule_spec)
                    RbdMirroringService.snapshot_schedule_add('', schedule_interval)

        return rbd_image_call(pool_name, namespace, image_name, _edit)

    @classmethod
    @ttl_cache_invalidator(RBD_IMAGE_REFS_CACHE_REFERENCE)
    def delete(cls, image_spec):
        pool_name, namespace, image_name = parse_image_spec(image_spec)

        image = RbdService.get_image(image_spec)
        snapshots = image['snapshots']
        for snap in snapshots:
            RbdSnapshotService.remove_snapshot(image_spec, snap['name'], snap['is_protected'])

        rbd_inst = rbd.RBD()
        return rbd_call(pool_name, namespace, rbd_inst.remove, image_name)

    @classmethod
    @ttl_cache_invalidator(RBD_IMAGE_REFS_CACHE_REFERENCE)
    def copy(cls, image_spec, dest_pool_name, dest_namespace, dest_image_name,
             snapshot_name=None, obj_size=None, features=None,
             stripe_unit=None, stripe_count=None, data_pool=None,
             configuration=None, metadata=None):
        pool_name, namespace, image_name = parse_image_spec(image_spec)

        def _src_copy(s_ioctx, s_img):
            def _copy(d_ioctx):
                # Set order
                l_order = None
                if obj_size and obj_size > 0:
                    l_order = int(round(math.log(float(obj_size), 2)))

                # Set features
                feature_bitmask = format_features(features)

                if snapshot_name:
                    s_img.set_snap(snapshot_name)

                s_img.copy(d_ioctx, dest_image_name, feature_bitmask, l_order,
                           stripe_unit, stripe_count, data_pool)
                RbdConfiguration(pool_ioctx=d_ioctx, image_name=dest_image_name).set_configuration(
                    configuration)
                if metadata:
                    with rbd.Image(d_ioctx, dest_image_name) as image:
                        RbdImageMetadataService(image).set_metadata(metadata)

            return rbd_call(dest_pool_name, dest_namespace, _copy)

        return rbd_image_call(pool_name, namespace, image_name, _src_copy)

    @classmethod
    @ttl_cache_invalidator(RBD_IMAGE_REFS_CACHE_REFERENCE)
    def flatten(cls, image_spec):
        def _flatten(ioctx, image):
            image.flatten()

        pool_name, namespace, image_name = parse_image_spec(image_spec)
        return rbd_image_call(pool_name, namespace, image_name, _flatten)

    @classmethod
    def move_image_to_trash(cls, image_spec, delay):
        pool_name, namespace, image_name = parse_image_spec(image_spec)
        rbd_inst = cls._rbd_inst
        return rbd_call(pool_name, namespace, rbd_inst.trash_move, image_name, delay)

    @classmethod
    def validate_namespace(cls, ioctx, namespace):
        namespaces = cls._rbd_inst.namespace_list(ioctx)
        if namespace and namespace not in namespaces:
            raise DashboardException(
                msg='Namespace not found',
                code='namespace_not_found',
                component='rbd')


class RbdSnapshotService(object):

    @classmethod
    def remove_snapshot(cls, image_spec, snapshot_name, unprotect=False):
        def _remove_snapshot(ioctx, img, snapshot_name, unprotect):
            if unprotect:
                img.unprotect_snap(snapshot_name)
            img.remove_snap(snapshot_name)

        pool_name, namespace, image_name = parse_image_spec(image_spec)
        return rbd_image_call(pool_name, namespace, image_name,
                              _remove_snapshot, snapshot_name, unprotect)


class RBDSchedulerInterval:
    def __init__(self, interval: str):
        self.amount = int(interval[:-1])
        self.unit = interval[-1]
        if self.unit not in 'wdhm':
            raise ValueError(f'Invalid interval unit {self.unit}')

    def __str__(self):
        return f'{self.amount}{self.unit}'


class RbdMirroringService:

    @classmethod
    def enable_image(cls, image_name: str, pool_name: str, namespace: str, mode: MIRROR_IMAGE_MODE):
        rbd_image_call(pool_name, namespace, image_name,
                       lambda ioctx, image: image.mirror_image_enable(mode))

    @classmethod
    def disable_image(cls, image_name: str, pool_name: str, namespace: str, force: bool = False):
        rbd_image_call(pool_name, namespace, image_name,
                       lambda ioctx, image: image.mirror_image_disable(force))

    @classmethod
    def promote_image(cls, image_name: str, pool_name: str, namespace: str, force: bool = False):
        rbd_image_call(pool_name, namespace, image_name,
                       lambda ioctx, image: image.mirror_image_promote(force))

    @classmethod
    def demote_image(cls, image_name: str, pool_name: str, namespace: str):
        rbd_image_call(pool_name, namespace, image_name,
                       lambda ioctx, image: image.mirror_image_demote())

    @classmethod
    def resync_image(cls, image_name: str, pool_name: str, namespace: str):
        rbd_image_call(pool_name, namespace, image_name,
                       lambda ioctx, image: image.mirror_image_resync())

    @classmethod
    def snapshot_schedule_add(cls, image_spec: str, interval: str):
        _rbd_support_command('rbd mirror snapshot schedule add', to_json=False,
                             level_spec=image_spec,
                             interval=str(RBDSchedulerInterval(interval)))

    @classmethod
    def snapshot_schedule_remove(cls, image_spec: str):
        _rbd_support_command('rbd mirror snapshot schedule remove', to_json=False,
                             level_spec=image_spec)

    @classmethod
    def _snapshot_schedule_query(cls, prefix: str, image_spec: str) -> dict:
        # The schedule is only extra information on an image, so a failed
        # query must not fail the request that shows the image.
        try:
            result = _rbd_support_command(prefix, level_spec=image_spec or None)
        except DashboardException as e:
            logger.warning('%s failed: %s', prefix, e)
            return {}
        return result if isinstance(result, dict) else {}

    @classmethod
    def snapshot_schedule_list(cls, image_spec: str = '') -> dict:
        return cls._snapshot_schedule_query('rbd mirror snapshot schedule list', image_spec)

    @classmethod
    def snapshot_schedule_status(cls, image_spec: str = '') -> dict:
        return cls._snapshot_schedule_query('rbd mirror snapshot schedule status', image_spec)

    @classmethod
    def get_snapshot_schedule_info(cls, image_spec: str = ''):
        """
        Retrieve snapshot schedule information by merging schedule list and status.

        Args:
            image_spec (str, optional): Specification of an RBD image. If empty,
                retrieves all schedule information.
                Format: "<pool_name>/<namespace_name>/<image_name>".

        Returns:
            Optional[List[Dict[str, Any]]]: A list of merged schedule information
            dictionaries if found, otherwise None.
        """
        schedule_info: List[Dict] = []

        # schedule list and status provide the schedule interval
        # and schedule timestamp respectively.
        schedule_list = cls.snapshot_schedule_list(image_spec)
        schedule_status = cls.snapshot_schedule_status(image_spec)

        if not schedule_list or not schedule_status:
            return None

        scheduled_images = schedule_status.get("scheduled_images", [])

        for _, schedule in schedule_list.items():
            name = schedule.get("name")
            if name is None:
                continue

            # find status entry for this schedule
            # by matching with the image name
            image = next((
                sched_image for sched_image in scheduled_images
                if sched_image.get("image") == name), None)
            if not image:
                continue

            # eventually we are merging both the list and status entries
            # all the needed info are fetched above and here we are just mapping
            # it to the dictionary so that in one function we get
            # the schedule related information.
            merged = {
                "name": name,
                "schedule_interval": schedule.get("schedule", []),
                "schedule_time": image.get("schedule_time")
            }
            schedule_info.append(merged)

        return schedule_info if schedule_info else None

    @classmethod
    def get_schedule_time_for_image(cls, image_spec: str):
        """Get the scheduled time for a specific image from schedule status."""
        schedule_status = cls.snapshot_schedule_status('')
        scheduled_images = schedule_status.get("scheduled_images", [])
        for img in scheduled_images:
            if img.get("image") == image_spec:
                return img.get("schedule_time")
        return None

    @classmethod
    def get_schedule_interval(cls, schedule_spec: str):
        """Get just the schedule interval for a given spec (pool or cluster)."""
        schedule_list = cls.snapshot_schedule_list('')
        if not schedule_list:
            return None

        for _, schedule in schedule_list.items():
            name = schedule.get("name")
            if name is not None and name == schedule_spec:
                return schedule.get("schedule", [])
        return None

    @classmethod
    def get_cluster_schedule(cls):
        """Get cluster-level schedule with inherited flag set."""
        cluster_schedule_info = cls.get_snapshot_schedule_info('')
        if cluster_schedule_info and len(cluster_schedule_info) > 0:
            schedule = cluster_schedule_info[0]
            schedule['inherited'] = 'cluster'
            return schedule
        return None


class RbdImageMetadataService(object):
    def __init__(self, image):
        self._image = image

    def list(self):
        result = self._image.metadata_list()
        # filter out configuration metadata
        return {v[0]: v[1] for v in result if not v[0].startswith('conf_')}

    def get(self, name):
        return self._image.metadata_get(name)

    def set(self, name, value):
        self._image.metadata_set(name, value)

    def remove(self, name):
        try:
            self._image.metadata_remove(name)
        except KeyError:
            pass

    def set_metadata(self, metadata):
        for name, value in metadata.items():
            if value is not None:
                self.set(name, value)
            else:
                self.remove(name)
