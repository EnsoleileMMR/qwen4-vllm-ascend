# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

# Qwen4 cases extracted from device/test_hardware_profile.py
import pytest
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


@pytest.mark.parametrize(
    "device_type,expected_min_rows",
    [
        (AscendDeviceType.A2, 2048),
        (AscendDeviceType.A3, 2048),
        (AscendDeviceType.A5, 1024),
    ],
)
def test_qwen4exp_hc_gate_mix_row_block_threshold(device_type, expected_min_rows):
    profile = get_hardware_profile(device_type)
    assert profile.qwen4exp_hc_gate_mix_row_block_min_rows == expected_min_rows
