"""Load the package under the name `voice_control` regardless of its directory
name, and stub the ROS 2 / hardware modules that are absent on a dev machine."""
import importlib.util
import sys
import types
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parents[1]


def _install_ros_stubs():
    try:
        import rclpy  # noqa: F401  (real ROS present: no stubs)
        return
    except ImportError:
        pass

    class _Param:
        def __init__(self, value):
            self.value = value

    class Node:
        def __init__(self, name):
            self._params, self._pubs, self._logs = {}, {}, []

        def declare_parameter(self, name, value=None, descriptor=None):
            self._params[name] = value

        def get_parameter(self, name):
            return _Param(self._params[name])

        def set_param(self, name, value):
            self._params[name] = value

        def create_publisher(self, msg_type, topic, qos):
            pub = types.SimpleNamespace(topic=topic, sent=[])
            pub.publish = pub.sent.append
            self._pubs[topic] = pub
            return pub

        def create_timer(self, period, cb):
            return types.SimpleNamespace(period=period, cb=cb)

        def get_logger(self):
            n = self

            class L:
                def _l(self, lvl, m):
                    n._logs.append((lvl, m))
                debug = lambda self, m: self._l('debug', m)      # noqa: E731
                info = lambda self, m: self._l('info', m)        # noqa: E731
                warning = lambda self, m: self._l('warning', m)  # noqa: E731
                error = lambda self, m: self._l('error', m)      # noqa: E731
            return L()

        def destroy_node(self):
            return True

    class _Vec:
        x = y = z = 0.0

    class Twist:
        def __init__(self):
            self.linear, self.angular = _Vec(), _Vec()
            self.linear.x = 0.0
            self.angular.z = 0.0

    class String:
        def __init__(self):
            self.data = ''

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    mod('rclpy', init=lambda args=None: None, ok=lambda: False, spin=lambda n: None,
        shutdown=lambda: None)
    mod('rclpy.node', Node=Node)
    mod('rclpy.executors', ExternalShutdownException=type('ExternalShutdownException',
                                                         (Exception,), {}))
    mod('geometry_msgs')
    mod('geometry_msgs.msg', Twist=Twist)
    mod('std_msgs')
    mod('std_msgs.msg', String=String)


_install_ros_stubs()
if 'voice_control' not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        'voice_control', PKG_DIR / '__init__.py',
        submodule_search_locations=[str(PKG_DIR)])
    module = importlib.util.module_from_spec(spec)
    sys.modules['voice_control'] = module
    spec.loader.exec_module(module)
