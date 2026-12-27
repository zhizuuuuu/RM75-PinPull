"""Resolve a physical USB serial to its current DirectShow capture endpoint.

Enumeration only reads DirectShow property bags and Windows PnP identities. It
does not bind a capture filter, start a stream, reset a device, or import cv2.
Indices are transient implementation details of OpenCV's CAP_DSHOW backend;
callers must configure and resolve serials on every camera open.

References:
https://learn.microsoft.com/en-us/windows/win32/directshow/selecting-a-capture-device
https://learn.microsoft.com/en-us/windows-hardware/drivers/install/retrieving-device-relations
https://github.com/opencv/opencv/blob/4.13.0/modules/videoio/src/cap_dshow.cpp
"""
from __future__ import annotations

import ctypes
import re
import sys
import uuid


class CameraIdentityError(RuntimeError):
    pass


def device_path_to_instance_id(device_path: str | None) -> str | None:
    """Decode a USB device-interface symbolic link, never a friendly name."""
    if not isinstance(device_path, str):
        return None
    path = device_path
    if path.lower().startswith('@device:pnp:'):
        path = path[len('@device:pnp:'):]
    if not path.startswith('\\\\?\\'):
        return None
    parts = path[4:].split('#')
    if len(parts) < 4 or parts[0].casefold() != 'usb' or not parts[3].startswith('{'):
        return None
    if not all(parts[:3]) or any('\\' in part or '/' in part for part in parts[:3]):
        return None
    return '\\'.join(parts[:3])


def _usb_identity(value):
    if not isinstance(value, str):
        return None
    parts = value.split('\\')
    if len(parts) != 3 or parts[0].casefold() != 'usb':
        return None
    match = re.search(r'(?:^|&)VID_([0-9A-F]{4})&PID_([0-9A-F]{4})(?:&|$)', parts[1], re.I)
    if not match:
        return None
    return (match.group(1).upper(), match.group(2).upper()), parts[1], parts[2]


def serials_from_identity_chain(identity_chain):
    """Accept USB parent serials for this VID/PID, not hub or port-derived IDs.

The camera interface often has a location-generated ID such as 6&...&0000.
Its same-VID/PID composite USB parent carries the serial. An unrelated parent
hub's serial must never be used as the camera's own identity.
"""
    parsed = [_usb_identity(value) for value in identity_chain]
    first = next((item for item in parsed if item is not None), None)
    if first is None:
        return []
    result = []
    for item in parsed:
        if item is None or item[0] != first[0] or re.search(r'(?:^|&)MI_[0-9A-F]{2}(?:&|$)', item[1], re.I):
            continue
        candidate = item[2]
        # '&' denotes Windows-generated instance components for the camera
        # devices handled here. Ambiguous identities are rejected, not guessed.
        if candidate and '&' not in candidate and candidate.casefold() not in {v.casefold() for v in result}:
            result.append(candidate)
    return result


def resolve_serial(serial: str, devices=None) -> dict:
    if not isinstance(serial, str) or not serial.strip() or serial != serial.strip():
        raise CameraIdentityError('Camera serial must be a nonempty string without surrounding whitespace')
    if devices is None:
        devices = enumerate_cameras()
    matches = [device for device in devices
               if any(isinstance(value, str) and value.casefold() == serial.casefold()
                      for value in device.get('serial_candidates', []))]
    if len(matches) != 1:
        if not matches:
            observed = sorted({value for device in devices for value in device.get('serial_candidates', [])})
            raise CameraIdentityError(f'USB camera serial {serial!r} was not found. Observed serials: {observed}. '
                                      'No camera index or friendly-name fallback is allowed.')
        raise CameraIdentityError(f'USB camera serial {serial!r} matches {len(matches)} capture endpoints; '
                                  'an explicit interface identity is required before opening it.')
    result = dict(matches[0])
    if type(result.get('index')) is not int or result['index'] < 0 or not result.get('device_path'):
        raise CameraIdentityError(f'Incomplete DirectShow identity for serial {serial!r}')
    result['requested_serial'] = serial
    return result


class _GUID(ctypes.Structure):
    _fields_ = [('data1', ctypes.c_uint32), ('data2', ctypes.c_uint16),
                ('data3', ctypes.c_uint16), ('data4', ctypes.c_ubyte * 8)]

    @classmethod
    def parse(cls, value):
        return cls.from_buffer_copy(uuid.UUID(value).bytes_le)


class _Record(ctypes.Structure):
    _fields_ = [('record', ctypes.c_void_p), ('record_info', ctypes.c_void_p)]


class _VariantValue(ctypes.Union):
    _fields_ = [('bstr', ctypes.c_void_p), ('ll', ctypes.c_int64), ('record', _Record)]


class _Variant(ctypes.Structure):
    _fields_ = [('vt', ctypes.c_uint16), ('reserved1', ctypes.c_uint16),
                ('reserved2', ctypes.c_uint16), ('reserved3', ctypes.c_uint16),
                ('value', _VariantValue)]


def _check_hresult(result, operation):
    if ctypes.c_int32(result).value < 0:
        raise CameraIdentityError(f'{operation} failed: HRESULT 0x{result & 0xffffffff:08X}')


class _WindowsAPI:
    """Small ctypes wrapper, created lazily so import remains portable."""
    def __init__(self):
        if sys.platform != 'win32':
            raise CameraIdentityError('DirectShow serial enumeration requires Windows Python')
        # Preserve raw HRESULTs, including RPC_E_CHANGED_MODE; OleDLL can
        # convert failed HRESULTs to exceptions before our handling runs.
        self.ole = ctypes.WinDLL('ole32')
        self.automation = ctypes.WinDLL('oleaut32')
        self.cfg = ctypes.WinDLL('cfgmgr32')
        self.HRESULT = ctypes.c_int32
        self.ULONG = ctypes.c_uint32
        self.ole.CoInitializeEx.argtypes = [ctypes.c_void_p, self.ULONG]
        self.ole.CoInitializeEx.restype = self.HRESULT
        self.ole.CoUninitialize.argtypes = []
        self.ole.CoUninitialize.restype = None
        self.ole.CoCreateInstance.argtypes = [ctypes.POINTER(_GUID), ctypes.c_void_p, self.ULONG,
                                             ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        self.ole.CoCreateInstance.restype = self.HRESULT
        self.automation.VariantClear.argtypes = [ctypes.POINTER(_Variant)]
        self.automation.VariantClear.restype = self.HRESULT
        self.cfg.CM_Locate_DevNodeW.argtypes = [ctypes.POINTER(self.ULONG), ctypes.c_wchar_p, self.ULONG]
        self.cfg.CM_Locate_DevNodeW.restype = self.ULONG
        self.cfg.CM_Get_Parent.argtypes = [ctypes.POINTER(self.ULONG), self.ULONG, self.ULONG]
        self.cfg.CM_Get_Parent.restype = self.ULONG
        self.cfg.CM_Get_Device_ID_Size.argtypes = [ctypes.POINTER(self.ULONG), self.ULONG, self.ULONG]
        self.cfg.CM_Get_Device_ID_Size.restype = self.ULONG
        self.cfg.CM_Get_Device_IDW.argtypes = [self.ULONG, ctypes.c_wchar_p, self.ULONG, self.ULONG]
        self.cfg.CM_Get_Device_IDW.restype = self.ULONG

    def method(self, pointer, index, restype, *arguments):
        table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *arguments)(table[index])

    def release(self, pointer):
        if pointer and pointer.value:
            self.method(pointer, 2, self.ULONG)(pointer)

    def read_property(self, bag, name):
        variant = _Variant()
        try:
            result = self.method(bag, 3, self.HRESULT, ctypes.c_wchar_p,
                                 ctypes.POINTER(_Variant), ctypes.c_void_p)(bag, name, ctypes.byref(variant), None)
            _check_hresult(result, f'IPropertyBag.Read({name})')
            if variant.vt != 8:  # VT_BSTR
                raise CameraIdentityError(f'{name} has unexpected VARIANT type {variant.vt}')
            return ctypes.wstring_at(variant.value.bstr) if variant.value.bstr else ''
        finally:
            self.automation.VariantClear(ctypes.byref(variant))

    def identity_chain(self, instance):
        chain = [instance]
        node = self.ULONG()
        result = self.cfg.CM_Locate_DevNodeW(ctypes.byref(node), instance, 0)
        if result:
            return chain, [f'CM_Locate_DevNodeW returned 0x{result:08X}']
        errors = []
        for _ in range(32):
            parent = self.ULONG()
            result = self.cfg.CM_Get_Parent(ctypes.byref(parent), node, 0)
            if result == 0x0D:  # CR_NO_SUCH_DEVNODE: top of tree
                break
            if result:
                errors.append(f'CM_Get_Parent returned 0x{result:08X}')
                break
            length = self.ULONG()
            result = self.cfg.CM_Get_Device_ID_Size(ctypes.byref(length), parent, 0)
            if result:
                errors.append(f'CM_Get_Device_ID_Size returned 0x{result:08X}')
                break
            if length.value > 32768:
                errors.append('Unreasonable parent device ID length')
                break
            buffer = ctypes.create_unicode_buffer(length.value + 1)
            result = self.cfg.CM_Get_Device_IDW(parent, buffer, length.value + 1, 0)
            if result:
                errors.append(f'CM_Get_Device_IDW returned 0x{result:08X}')
                break
            if buffer.value.casefold() in {item.casefold() for item in chain}:
                errors.append('PnP parent cycle detected')
                break
            chain.append(buffer.value)
            node = parent
        else:
            errors.append('PnP parent chain exceeded 32 levels')
        return chain, errors


def _enumerate_directshow(api):
    system_class = _GUID.parse('62BE5D10-60EB-11D0-BD3B-00A0C911CE86')
    enum_interface = _GUID.parse('29840822-5B84-11D0-BD3B-00A0C911CE86')
    capture_category = _GUID.parse('860BB310-5D01-11D0-BD3B-00A0C911CE86')
    property_interface = _GUID.parse('55272A00-42CB-11CE-8135-00AA004BB851')
    device_enum, moniker_enum = ctypes.c_void_p(), ctypes.c_void_p()
    result = api.ole.CoInitializeEx(None, 2)  # COINIT_APARTMENTTHREADED
    initialized = result in (0, 1)
    if not initialized and (result & 0xffffffff) != 0x80010106:  # RPC_E_CHANGED_MODE
        _check_hresult(result, 'CoInitializeEx')
    records = []
    try:
        result = api.ole.CoCreateInstance(ctypes.byref(system_class), None, 1,
                                          ctypes.byref(enum_interface), ctypes.byref(device_enum))
        _check_hresult(result, 'CoCreateInstance(SystemDeviceEnum)')
        result = api.method(device_enum, 3, api.HRESULT, ctypes.POINTER(_GUID),
                            ctypes.POINTER(ctypes.c_void_p), api.ULONG)(
                                device_enum, ctypes.byref(capture_category), ctypes.byref(moniker_enum), 0)
        if result == 1:
            return []
        _check_hresult(result, 'CreateClassEnumerator(VideoInputDeviceCategory)')
        index = 0
        while True:
            moniker, bag = ctypes.c_void_p(), ctypes.c_void_p()
            fetched = api.ULONG()
            result = api.method(moniker_enum, 3, api.HRESULT, api.ULONG,
                                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(api.ULONG))(
                                    moniker_enum, 1, ctypes.byref(moniker), ctypes.byref(fetched))
            if result == 1:
                break
            _check_hresult(result, 'IEnumMoniker.Next')
            if fetched.value != 1 or not moniker.value:
                raise CameraIdentityError('DirectShow returned an invalid moniker')
            record = {'index': index, 'name': None, 'device_path': None, 'device_instance_id': None,
                      'identity_chain': [], 'serial_candidates': [], 'identity_errors': []}
            # OpenCV getDevice increments for every moniker, even when a
            # property bag fails. Never renumber or sort the capture endpoints.
            index += 1
            try:
                result = api.method(moniker, 9, api.HRESULT, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))(
                                        moniker, None, None, ctypes.byref(property_interface), ctypes.byref(bag))
                _check_hresult(result, 'IMoniker.BindToStorage(IPropertyBag)')
                for property_name, key in (('FriendlyName', 'name'), ('DevicePath', 'device_path')):
                    try:
                        record[key] = api.read_property(bag, property_name)
                    except Exception as exc:
                        record['identity_errors'].append(str(exc))
            except Exception as exc:
                record['identity_errors'].append(str(exc))
            finally:
                api.release(bag)
                api.release(moniker)
            instance = device_path_to_instance_id(record['device_path'])
            record['device_instance_id'] = instance
            if instance is not None:
                chain, errors = api.identity_chain(instance)
                record['identity_chain'] = chain
                record['identity_errors'].extend(errors)
                record['serial_candidates'] = serials_from_identity_chain(chain)
            records.append(record)
        return records
    finally:
        api.release(moniker_enum)
        api.release(device_enum)
        if initialized:
            api.ole.CoUninitialize()


def enumerate_cameras() -> list[dict]:
    """Read current DirectShow endpoints and their USB identities, no capture."""
    return _enumerate_directshow(_WindowsAPI())


if __name__ == '__main__':
    import json
    print(json.dumps(enumerate_cameras(), ensure_ascii=False, indent=2))
