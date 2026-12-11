"""The native probe may signal only the exact, validated Qt page renderer."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import psutil

from native_qt_recovery_probe import owned_page_renderer


class OwnedPageRendererTests(unittest.TestCase):
    def setUp(self):
        self.uid = SimpleNamespace(real=1000, effective=1000)
        self.page = Mock(pid=123, uids=Mock(return_value=self.uid), is_running=Mock(return_value=True))
        self.spare = Mock(pid=456)
        self.owner = Mock(uids=Mock(return_value=self.uid), children=Mock(return_value=[self.spare, self.page]))
        self.samefile = self.enterContext(patch("native_qt_recovery_probe.os.path.samefile", return_value=True))
        self.qt_exe = "/qt/libexec/QtWebEngineProcess"

    def test_exact_page_pid_accepts_owned_qt_child_without_argv_role(self):
        self.page.cmdline.return_value = ["zygote"]
        self.assertIs(owned_page_renderer(self.owner, 123, self.qt_exe), self.page)
        self.owner.children.assert_called_once_with(recursive=True)
        self.samefile.assert_called_once_with("/proc/123/exe", self.qt_exe)
        self.page.cmdline.assert_not_called()
        self.spare.uids.assert_not_called()

    def test_rejects_nonchild_missing_pid_and_previously_killed_pid(self):
        self.assertIsNone(owned_page_renderer(self.owner, 789, self.qt_exe))
        self.assertIsNone(owned_page_renderer(self.owner, 0, self.qt_exe))
        self.assertIsNone(owned_page_renderer(self.owner, 123, self.qt_exe, exclude=123))
        self.samefile.assert_not_called()

    def test_rejects_different_uid_and_changed_executable(self):
        with patch.object(self.page.uids, "return_value", SimpleNamespace(real=1000, effective=1001)):
            self.assertIsNone(owned_page_renderer(self.owner, 123, self.qt_exe))
            self.samefile.assert_not_called()
        self.samefile.return_value = False
        self.assertIsNone(owned_page_renderer(self.owner, 123, self.qt_exe))

    def test_rejects_process_that_exits_during_inspection(self):
        self.page.is_running.side_effect = [True, False]
        self.assertIsNone(owned_page_renderer(self.owner, 123, self.qt_exe))
        self.page.is_running.side_effect = None
        self.page.uids.side_effect = psutil.NoSuchProcess(123)
        self.assertIsNone(owned_page_renderer(self.owner, 123, self.qt_exe))

    def test_cannot_signal_when_proc_executable_access_is_blocked(self):
        self.samefile.side_effect = PermissionError
        self.assertIsNone(owned_page_renderer(self.owner, 123, self.qt_exe))
