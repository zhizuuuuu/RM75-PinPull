from pathlib import Path
import ctypes
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from client import windows_cameras as cameras


def endpoint(index, serial, name='Same camera name'):
    return {'index': index, 'name': name, 'device_path': rf'\\?\usb#vid_1234&pid_5678#{serial}#{{guid}}\global',
            'serial_candidates': [serial], 'identity_chain': []}


class FakeDirectShow:
    """Metadata-only COM fake: unsupported calls (including BindToObject) fail."""
    HRESULT = ctypes.c_int32
    ULONG = ctypes.c_uint32

    def __init__(self, devices, initialize_result=0):
        self.ole = self
        self.devices = devices
        self.initialize_result = initialize_result
        self.cursor = 0
        self.released = []
        self.uninitialized = 0

    @staticmethod
    def assign(pointer, value, kind=ctypes.c_void_p):
        ctypes.cast(pointer, ctypes.POINTER(kind))[0] = value

    def CoInitializeEx(self, *_):
        return self.initialize_result

    def CoUninitialize(self):
        self.uninitialized += 1

    def CoCreateInstance(self, *args):
        self.assign(args[-1], 100)
        return 0

    def method(self, pointer, index, *_):
        if pointer.value == 100 and index == 3:
            def create_category(_this, _category, output, _flags):
                self.assign(output, 200)
                return 0
            return create_category
        if pointer.value == 200 and index == 3:
            def next_moniker(_this, _count, output, fetched):
                if self.cursor == len(self.devices):
                    return 1
                self.assign(output, 300 + self.cursor)
                self.assign(fetched, 1, self.ULONG)
                self.cursor += 1
                return 0
            return next_moniker
        if 300 <= pointer.value < 400 and index == 9:
            def bind_to_storage(_this, _context, _left, _iid, output):
                item = self.devices[pointer.value - 300]
                if item.get('bag_error'):
                    return -2147467259
                self.assign(output, 400 + pointer.value - 300)
                return 0
            return bind_to_storage
        raise AssertionError(f'Unexpected COM operation: pointer={pointer.value}, method={index}')

    def read_property(self, pointer, name):
        item = self.devices[pointer.value - 400]
        if name == 'FriendlyName':
            return item['name']
        if name == 'DevicePath':
            return item['device_path']
        raise AssertionError(name)

    def release(self, pointer):
        if pointer.value:
            self.released.append(pointer.value)

    def identity_chain(self, instance):
        return [instance], []


class IdentityTests(unittest.TestCase):
    def test_usb_interface_path_to_instance(self):
        self.assertEqual(cameras.device_path_to_instance_id(
            r'\\?\usb#vid_1234&pid_5678&mi_00#6&123&0&0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global'),
            r'usb\vid_1234&pid_5678&mi_00\6&123&0&0000')
        self.assertEqual(cameras.device_path_to_instance_id(
            r'@device:pnp:\\?\USB#VID_1234&PID_5678#SN00000000001#{guid}\global'),
            r'USB\VID_1234&PID_5678\SN00000000001')
        for value in (None, 'USB Camera SN00000000001', r'\\?\root#virtual#001#{guid}', 'usb#vid#serial'):
            self.assertIsNone(cameras.device_path_to_instance_id(value))

    def test_serial_is_taken_from_same_camera_usb_parent_not_hub(self):
        chain = [r'USB\VID_1234&PID_5678&MI_00\6&PORT&0&0000',
                 r'USB\VID_1234&PID_5678\SN00000000001',
                 r'USB\VID_9999&PID_1111\HUB_SERIAL', r'PCI\DEVICE\PORT']
        self.assertEqual(cameras.serials_from_identity_chain(chain), ['SN00000000001'])

    def test_location_generated_id_is_not_a_serial(self):
        self.assertEqual(cameras.serials_from_identity_chain([
            r'USB\VID_1234&PID_5678&MI_00\6&PORT&0&0000', r'USB\VID_1234&PID_5678\5&PORT&0&3']), [])

    def test_order_changes_resolve_by_exact_serial(self):
        first = [endpoint(1, 'SN00000000001'), endpoint(4, 'SN00000000002')]
        changed = [endpoint(7, 'SN00000000002'), endpoint(2, 'SN00000000001')]
        self.assertEqual(cameras.resolve_serial('SN00000000001', first)['index'], 1)
        self.assertEqual(cameras.resolve_serial('sn00000000001', changed)['index'], 2)
        self.assertEqual(cameras.resolve_serial('SN00000000002', changed)['index'], 7)

    def test_no_substring_or_friendly_name_fallback(self):
        devices = [endpoint(3, 'SN000000000010', name='SN00000000001')]
        with self.assertRaisesRegex(cameras.CameraIdentityError, 'not found'):
            cameras.resolve_serial('SN00000000001', devices)

    def test_duplicate_serial_capture_endpoints_are_ambiguous(self):
        with self.assertRaisesRegex(cameras.CameraIdentityError, '2 capture endpoints'):
            cameras.resolve_serial('SN00000000001', [endpoint(0,'SN00000000001'), endpoint(1,'SN00000000001')])

    def test_resolve_enumerates_when_no_snapshot_provided(self):
        with patch.object(cameras, 'enumerate_cameras', return_value=[endpoint(6,'SN00000000001')]) as enumerate_mock:
            result = cameras.resolve_serial('SN00000000001')
        enumerate_mock.assert_called_once_with()
        self.assertEqual(result['requested_serial'], 'SN00000000001')

    def test_import_on_linux_does_not_load_windows_dlls(self):
        with patch.object(cameras.sys, 'platform', 'linux'):
            with self.assertRaisesRegex(cameras.CameraIdentityError, 'Windows Python'):
                cameras.enumerate_cameras()

    def test_empty_or_incomplete_identity_rejected(self):
        for value in ('', ' SN00000000001', None):
            with self.assertRaises(cameras.CameraIdentityError): cameras.resolve_serial(value, [])
        item = endpoint(0, 'SN00000000001'); item['device_path'] = None
        with self.assertRaisesRegex(cameras.CameraIdentityError, 'Incomplete'):
            cameras.resolve_serial('SN00000000001', [item])

    def test_failed_property_bag_preserves_actual_directshow_index(self):
        api = FakeDirectShow([{'bag_error': True}, endpoint(99, 'SN00000000002'),
                              endpoint(99, 'SN00000000001')])
        devices = cameras._enumerate_directshow(api)
        self.assertEqual([item['index'] for item in devices], [0, 1, 2])
        self.assertTrue(devices[0]['identity_errors'])
        self.assertEqual(cameras.resolve_serial('SN00000000001', devices)['index'], 2)
        self.assertEqual(cameras.resolve_serial('SN00000000002', devices)['index'], 1)
        self.assertEqual(api.released, [300, 401, 301, 402, 302, 200, 100])
        self.assertEqual(api.uninitialized, 1)

    def test_existing_com_apartment_is_not_uninitialized(self):
        api = FakeDirectShow([], initialize_result=ctypes.c_int32(0x80010106).value)
        self.assertEqual(cameras._enumerate_directshow(api), [])
        self.assertEqual(api.uninitialized, 0)
        self.assertEqual(api.released, [200, 100])

    def test_com_already_initialized_success_is_balanced(self):
        api = FakeDirectShow([], initialize_result=1)
        self.assertEqual(cameras._enumerate_directshow(api), [])
        self.assertEqual(api.uninitialized, 1)

    def test_enumeration_failure_releases_com_objects(self):
        api = FakeDirectShow([endpoint(0, 'SN00000000001')])
        with patch.object(api, 'identity_chain', side_effect=RuntimeError('PnP failed')):
            with self.assertRaisesRegex(RuntimeError, 'PnP failed'):
                cameras._enumerate_directshow(api)
        self.assertEqual(api.released, [400, 300, 200, 100])
        self.assertEqual(api.uninitialized, 1)


if __name__ == '__main__': unittest.main()
