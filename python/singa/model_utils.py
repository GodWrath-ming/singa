# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =============================================================================

"""Utilities for inspecting SINGA models and layers."""


def count_parameters(target):
    """Return the total number of scalar parameters in a layer or model.

    The target is expected to expose SINGA's ``get_params()`` interface.
    Only initialized parameters returned by ``get_params()`` are counted.

    Args:
        target: A SINGA ``Layer`` or ``Model`` instance.

    Returns:
        int: Total number of scalar parameter values.

    Raises:
        TypeError: If ``target`` does not provide a callable ``get_params``.

    Example::

        from singa import model_utils

        total = model_utils.count_parameters(model)
        print('parameter count:', total)
    """
    get_params = getattr(target, 'get_params', None)
    if not callable(get_params):
        raise TypeError('target must provide a callable get_params() method')

    total = 0
    for param in get_params().values():
        size = 1
        for dim in param.shape:
            size *= int(dim)
        total += size

    return total
