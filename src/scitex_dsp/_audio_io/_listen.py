#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# File: ./scitex_repo/src/scitex/dsp/_listen.py

import sys

import scitex_logging as slogging


def _import_sounddevice():
    """Import the optional ``sounddevice`` engine (``scitex-dsp[all]``)."""
    try:
        import sounddevice
    except (ImportError, OSError) as exc:
        raise ImportError(
            "Audio device selection requires sounddevice and PortAudio. Install "
            "PortAudio for your system and install sounddevice via "
            "`pip install scitex-dsp[all]` (or `pip install sounddevice`)."
        ) from exc
    return sounddevice


def list_and_select_device(
    *,
    query_devices=None,
    input_fn=None,
    print_fn=None,
) -> int:
    """
    List available audio devices and prompt user to select one.

    Parameters
    ----------
    query_devices : callable, optional
        Callable returning the list of audio devices. Defaults to
        ``sounddevice.query_devices``.
    input_fn : callable, optional
        Callable taking a prompt string and returning user input.
        Defaults to the builtin ``input``.
    print_fn : callable, optional
        Callable receiving prompts, errors, and the device listing.
        Defaults to the prefix-free stdout console of scitex-logging.

    Example
    -------
    >>> device_id = list_and_select_device()
    Available audio devices:
    ...
    Enter the ID of the device you want to use:

    Returns
    -------
    int
        Selected device ID
    """
    if query_devices is None:
        query_devices = _import_sounddevice().query_devices
    portaudio_error = getattr(
        sys.modules.get("sounddevice"), "PortAudioError", ValueError
    )
    if input_fn is None:
        input_fn = input
    if print_fn is None:
        console = slogging.getPlainConsole(__name__)

        def print_fn(message):
            console.emit(str(message))

    try:
        print_fn("Available audio devices:")
        devices = query_devices()
        print_fn(devices)
        device_id = int(input_fn("Enter the ID of the device you want to use: "))
        if device_id not in range(len(devices)):
            raise ValueError(f"Invalid device ID: {device_id}")
        return device_id
    except (ValueError, portaudio_error) as err:
        print_fn(f"Error during device selection: {err}")
        return 0


# EOF
