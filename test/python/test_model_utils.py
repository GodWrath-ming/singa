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

import unittest

from singa import model_utils


class FakeParam(object):

    def __init__(self, shape):
        self.shape = shape


class FakeModel(object):

    def __init__(self, params):
        self._params = params

    def get_params(self):
        return self._params


class TestCountParameters(unittest.TestCase):

    def test_counts_all_parameter_elements(self):
        target = FakeModel({
            'linear.W': FakeParam((4, 3)),
            'linear.b': FakeParam((3,)),
            'scalar': FakeParam(()),
        })

        self.assertEqual(model_utils.count_parameters(target), 16)

    def test_empty_parameter_dict(self):
        self.assertEqual(model_utils.count_parameters(FakeModel({})), 0)

    def test_rejects_object_without_get_params(self):
        with self.assertRaises(TypeError):
            model_utils.count_parameters(object())


if __name__ == '__main__':
    unittest.main()
