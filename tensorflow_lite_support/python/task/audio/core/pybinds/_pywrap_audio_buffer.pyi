# Copyright 2023 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import collections.abc
import numpy
import numpy.typing
import typing

class AudioBuffer:
    def __init__(self, arg0: collections.abc.Buffer, arg1: typing.SupportsInt | typing.SupportsIndex, arg2: AudioFormat) -> None: ...
    def __buffer__(self, *args, **kwargs): ...
    def __release_buffer__(self, *args, **kwargs): ...
    @property
    def audio_format(self) -> AudioFormat: ...
    @property
    def buffer_size(self) -> int: ...
    @property
    def float_buffer(self) -> numpy.typing.NDArray[numpy.float32]: ...

class AudioFormat:
    def __init__(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def channels(self) -> int: ...
    @property
    def sample_rate(self) -> int: ...

def LoadAudioBufferFromFile(arg0: str, arg1: typing.SupportsInt | typing.SupportsIndex, arg2: typing.SupportsInt | typing.SupportsIndex, arg3: collections.abc.Buffer) -> AudioBuffer: ...
