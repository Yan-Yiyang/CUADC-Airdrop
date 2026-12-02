"""同步命令门控、超时取消与状态未知锁存回归测试。"""

from __future__ import annotations

import concurrent.futures
import queue
import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest
from mavsdk.plugins.action import ActionError, ActionResult

from airdrop.mission.items import MissionItem
from airdrop.telemetry._operations import OperationTimeout, get_operation_gate
from airdrop.telemetry.controller import ControllerError, DroneController
from airdrop.telemetry.mavsdk_thread import MavsdkThread
from airdrop.telemetry.models import Command


class CommandThread:
    """离线单线程同步命令执行器，模拟 MAVSDK 线程的 ``submit`` 接口。"""

    def __init__(self) -> None:
        self._queue: queue.Queue[
            tuple[Callable[[], Any], concurrent.futures.Future[Any]] | None
        ] = queue.Queue()
        self.drone: Any = None
        self.thread = threading.Thread(target=self._run, name="test-cmd-thread", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            fn, future = item
            try:
                future.set_result(fn())
            except BaseException as exc:  # noqa: BLE001 - 将执行线程异常回传给 Future
                future.set_exception(exc)

    def submit(self, fn: Callable[[], Any]) -> concurrent.futures.Future[Any]:
        future: concurrent.futures.Future[Any] = concurrent.futures.Future()
        self._queue.put((fn, future))
        return future

    def require_drone(self) -> Any:
        return self.drone

    def close(self) -> None:
        self._queue.put(None)
        self.thread.join(timeout=1.0)
        assert not self.thread.is_alive(), "测试命令线程未能在期限内退出"


class BlockingAction:
    """可控的同步阻塞假动作，用于验证超时门控、排空与恢复串行化。"""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release_hold = threading.Event()
        self.hold_finished = threading.Event()
        self.rtl_entered = threading.Event()

    def hold(self) -> None:
        self.entered.set()
        try:
            self.release_hold.wait(timeout=5.0)
        finally:
            self.hold_finished.set()

    def return_to_launch(self) -> None:
        self.rtl_entered.set()


def test_timeout_waits_real_completion_and_queued_recovery_cannot_run_late() -> None:
    """前序阻塞调用未返回前，排空必须等待且超时的恢复动作不得迟到下发。"""
    thread = CommandThread()
    action = BlockingAction()
    releases: list[int] = []

    class Gripper:
        def release(self, instance: int) -> None:
            releases.append(instance)

    thread.drone = SimpleNamespace(action=action, gripper=Gripper())
    controller = DroneController(cast(Any, thread), timeout=0.08)
    recover_result: concurrent.futures.Future[Exception | None] = concurrent.futures.Future()

    def try_recover() -> None:
        try:
            controller.rtl()
        except ControllerError as exc:
            recover_result.set_result(exc)
        else:
            recover_result.set_result(None)

    try:
        with pytest.raises(ControllerError, match="结果未知|内没有结果|超时"):
            controller.hold()
        assert action.entered.wait(1.0), "hold 未进入执行线程"

        drain_started = threading.Event()
        drained = threading.Event()

        def drain_controller() -> None:
            drain_started.set()
            controller.wait_pending(timeout=1.0)
            drained.set()

        drainer = threading.Thread(target=drain_controller, daemon=True)
        drainer.start()
        assert drain_started.wait(1.0)
        assert not drained.wait(0.02), "调用方超时后未返回的同步调用不能冒充已收尾"

        caller = threading.Thread(target=try_recover, daemon=True)
        caller.start()
        failure = recover_result.result(timeout=1.0)
        assert isinstance(failure, ControllerError)
        assert not action.rtl_entered.is_set(), "前序调用阻塞期间不能执行恢复动作"

        # 前序调用随后返回时，已超时的恢复请求也不得被迟到执行。
        action.release_hold.set()
        assert action.hold_finished.wait(1.0), "阻塞调用未能按测试门闩返回"
        assert drained.wait(1.0), "wait_pending 未等待到同步调用真实结束"
        drainer.join(timeout=1.0)
        assert not drainer.is_alive()
        caller.join(timeout=1.0)
        assert not caller.is_alive()
        assert not action.rtl_entered.is_set(), "超时退出的恢复动作被迟到下发"

        # 未知状态允许新的显式恢复动作，但不解除对后续普通变更动作的锁存。
        controller.rtl()
        assert action.rtl_entered.is_set()
        with pytest.raises(ControllerError, match="未知|确认"):
            controller.gripper_release()
        assert releases == [], "恢复动作不应清除远端状态未知锁存"
    finally:
        action.release_hold.set()
        thread.close()


def test_on_cancel_called_once_and_wait_idle_waits_for_blocking_call() -> None:
    """超时仅触发一次 ``on_cancel`` 钩子，且 ``wait_idle`` 必须等待底层调用真实返回。"""
    thread = CommandThread()
    gate = get_operation_gate(thread)
    entered = threading.Event()
    cancel_seen = threading.Event()
    release_op = threading.Event()
    op_finished = threading.Event()
    cancel_count = 0

    def blocking_op() -> str:
        entered.set()
        try:
            release_op.wait(timeout=5.0)
            return "ok"
        finally:
            op_finished.set()

    def on_cancel() -> None:
        nonlocal cancel_count
        cancel_count += 1
        cancel_seen.set()

    try:
        with pytest.raises(OperationTimeout, match="超时|没有结果"):
            gate.run(
                thread.submit,
                blocking_op,
                timeout=0.05,
                label="阻塞操作",
                mutating=True,
                on_cancel=on_cancel,
            )
        assert entered.wait(1.0)
        assert cancel_seen.wait(1.0), "超时后应触发 on_cancel 钩子"
        assert cancel_count == 1

        # 再次等待收尾超时时，不得重复触发前序操作的 on_cancel。
        with pytest.raises(OperationTimeout, match="前序|收尾|超时"):
            gate.run(
                thread.submit,
                lambda: None,
                timeout=0.04,
                label="后续恢复",
                mutating=True,
                recovery=True,
            )
        assert cancel_count == 1, "后续等待超时不应重复调用前序 on_cancel"

        idle_done = threading.Event()

        def waiter() -> None:
            gate.wait_idle(timeout=1.0)
            idle_done.set()

        t = threading.Thread(target=waiter, daemon=True)
        t.start()
        assert not idle_done.wait(0.03), "on_cancel 不得伪造操作已完成"

        release_op.set()
        assert op_finished.wait(1.0)
        assert idle_done.wait(1.0), "底层调用返回后 wait_idle 必须立即放行"
        t.join(timeout=1.0)
        assert not t.is_alive()
    finally:
        release_op.set()
        thread.close()


def test_cancellation_resistant_operation_blocks_recovery_until_it_finishes() -> None:
    """传输取消钩子返回后底层上传仍在阻塞时，gate 继续阻止恢复动作直到其返回。"""
    thread = CommandThread()
    cancel_seen = threading.Event()
    operation_finished = threading.Event()
    recovery_entered = threading.Event()
    finish_operation = threading.Event()
    cancel_calls = 0

    class ResistantMissionRaw:
        def upload_mission(self, _items: Any) -> None:
            try:
                finish_operation.wait(timeout=5.0)
            finally:
                operation_finished.set()

        def cancel_mission_upload(self) -> None:
            nonlocal cancel_calls
            cancel_calls += 1
            cancel_seen.set()

    class Action:
        def return_to_launch(self) -> None:
            recovery_entered.set()

    thread.drone = SimpleNamespace(mission_raw=ResistantMissionRaw(), action=Action())
    first = DroneController(cast(Any, thread), timeout=0.08)
    second = DroneController(cast(Any, thread), timeout=0.08)
    try:
        with pytest.raises(ControllerError, match="结果未知|内没有结果|超时"):
            first.upload_mission((MissionItem.waypoint(47.0, 8.0, 20.0),))
        assert cancel_seen.wait(1.0), "上传超时未调用 cancel_mission_upload"
        assert cancel_calls == 1

        with pytest.raises(ControllerError, match="未知|超时|没有结果"):
            second.rtl()
        assert not recovery_entered.is_set(), "旧操作仍在阻塞运行时下发了 RTL"
        assert cancel_calls == 1, "等待前序收尾超时不得重复取消"

        finish_operation.set()
        assert operation_finished.wait(1.0), "阻塞上传未按测试门闩结束"
        second.rtl()
        assert recovery_entered.is_set()
    finally:
        finish_operation.set()
        thread.close()


def test_query_sdk_timeout_does_not_poison_mutating_actions() -> None:
    """查询本身收到 SDK TimeoutError 后，可继续执行普通动作。"""
    thread = CommandThread()
    hold_entered = threading.Event()

    class Action:
        def hold(self) -> None:
            hold_entered.set()

        def return_to_launch(self) -> None:
            pass

    class Telemetry:
        def get_gps_global_origin(self) -> Any:
            raise TimeoutError("SDK 查询超时")

    thread.drone = SimpleNamespace(action=Action(), telemetry=Telemetry())
    controller = DroneController(cast(Any, thread), timeout=0.5)
    try:
        assert controller.request_origin() is None
        controller.hold()
        assert hold_entered.is_set()
    finally:
        thread.close()


def test_send_command_and_controller_share_thread_gate() -> None:
    """send_command 排队在 controller 的未收尾操作后，超时后不得迟到下发。"""
    worker = CommandThread()
    altitude_calls: list[float] = []

    class CommandAction(BlockingAction):
        def set_takeoff_altitude(self, altitude_m: float) -> None:
            altitude_calls.append(altitude_m)

    action = CommandAction()
    sdk_thread = MavsdkThread(reconnect=False)
    sdk_thread._drone = cast(Any, SimpleNamespace(action=action))
    sdk_thread.submit = worker.submit  # type: ignore[method-assign]
    controller = DroneController(sdk_thread, timeout=0.06)
    try:
        with pytest.raises(ControllerError, match="结果未知|超时|没有结果"):
            controller.hold()
        assert action.entered.wait(1.0)

        result = sdk_thread.send_command(
            Command("set_takeoff_altitude", {"altitude_m": 42.0}), timeout=0.06
        )
        assert not result.success
        assert altitude_calls == [], "等待 controller 收尾超时的指令不应被提交"

        action.release_hold.set()
        assert action.hold_finished.wait(1.0)
        # 排空命令线程中已有工作项，确认没有迟到调用。
        worker.submit(lambda: None).result(timeout=1.0)
        assert altitude_calls == []
    finally:
        action.release_hold.set()
        worker.close()


def test_sdk_timeout_on_mutation_latches_unknown_result() -> None:
    """MAVSDK 4.x 自身 TIMEOUT 结果不是调用方 deadline，仍锁存变更结果未知。"""
    thread = CommandThread()
    releases: list[int] = []

    class SdkTimeout(RuntimeError):
        result = SimpleNamespace(name="TIMEOUT")

    class Action:
        def hold(self) -> None:
            raise SdkTimeout("插件超时")

        def return_to_launch(self) -> None:
            pass

    class Gripper:
        def release(self, instance: int) -> None:
            releases.append(instance)

    thread.drone = SimpleNamespace(action=Action(), gripper=Gripper())
    controller = DroneController(cast(Any, thread), timeout=0.5)
    try:
        with pytest.raises(ControllerError, match="SDK 调用超时|TIMEOUT"):
            controller.hold()
        with pytest.raises(ControllerError, match="结果未知|确认"):
            controller.gripper_release()
        assert releases == []
    finally:
        thread.close()


def test_submit_failure_leaves_gate_usable_without_running_factory() -> None:
    """submit 拒绝任务时不执行 factory 且清空在途状态，随后仍可正常提交。"""
    factory_calls: list[str] = []
    worker = CommandThread()

    class FailedSubmitThread:
        def __init__(self) -> None:
            self.fail_submit = True
            self.submitted: list[Callable[[], Any]] = []

        def submit(self, fn: Callable[[], Any]) -> concurrent.futures.Future[Any]:
            self.submitted.append(fn)
            if self.fail_submit:
                raise RuntimeError("命令线程已关闭")
            return worker.submit(fn)

        def require_drone(self) -> Any:
            return SimpleNamespace(action=SimpleNamespace(hold=hold))

    def hold() -> None:
        factory_calls.append("called")

    thread = FailedSubmitThread()
    controller = DroneController(cast(Any, thread), timeout=0.5)
    try:
        with pytest.raises(ControllerError, match="命令线程已关闭"):
            controller.hold()
        assert factory_calls == []
        assert len(thread.submitted) == 1
        assert callable(thread.submitted[0])

        thread.fail_submit = False
        controller.hold()
        assert factory_calls == ["called"], "失败提交后 gate 应允许后续正常操作"
    finally:
        worker.close()


def test_nested_transaction_uses_outer_deadline() -> None:
    """复合调用内层操作继承外层剩余预算，不重置整个 timeout。"""
    thread = CommandThread()
    gate = get_operation_gate(thread)
    submits: list[bool] = []

    def submit(fn: Callable[[], Any]) -> concurrent.futures.Future[Any]:
        submits.append(True)
        return thread.submit(fn)

    def operation() -> None:
        threading.Event().wait(1.0)

    try:
        with gate.transaction(0.03, "外层事务"):
            threading.Event().wait(0.05)
            with pytest.raises(OperationTimeout, match="预算已耗尽|锁超时"):
                gate.run(
                    submit,
                    operation,
                    timeout=1.0,
                    label="内层调用",
                    mutating=True,
                )
        assert submits == [], "共享截止时间已耗尽后不应提交内层调用"
    finally:
        thread.close()


def test_mavsdk_submit_passes_remaining_budget_to_start() -> None:
    """submit 把复合调用的剩余预算传给慢 start，耗尽后不调度操作。"""
    sdk_thread = MavsdkThread(reconnect=False)
    gate = get_operation_gate(sdk_thread)
    start_budgets: list[float] = []
    factory_calls: list[bool] = []

    def slow_start(timeout: float = 5.0) -> None:
        start_budgets.append(timeout)
        threading.Event().wait(timeout + 0.02)

    sdk_thread.start = slow_start  # type: ignore[method-assign]

    def operation() -> None:
        factory_calls.append(True)

    with (
        gate.transaction(0.03, "带预算的复合调用"),
        pytest.raises(OperationTimeout, match="预算已耗尽|超时"),
    ):
        gate.run(
            sdk_thread.submit,
            operation,
            timeout=1.0,
            label="提交指令",
            mutating=True,
        )
    assert len(start_budgets) == 1
    assert 0 < start_budgets[0] <= 0.03
    assert factory_calls == [], "start 耗尽预算后不能将操作排入命令线程"


def test_timeout_before_wrapper_starts_does_not_call_factory_when_later_scheduled() -> None:
    """submit 暂存工作项后调用方超时，迟到调度必须跳过 factory。"""
    worker = CommandThread()
    hold_calls: list[str] = []
    rtl_calls: list[str] = []

    class Action:
        def hold(self) -> None:
            hold_calls.append("hold")

        def return_to_launch(self) -> None:
            rtl_calls.append("rtl")

    class DeferredSubmitThread:
        def __init__(self) -> None:
            self.defer = True
            self.submitted: list[Callable[[], Any]] = []
            self.pending: concurrent.futures.Future[Any] | None = None
            self.drone = SimpleNamespace(action=Action())

        def submit(self, fn: Callable[[], Any]) -> concurrent.futures.Future[Any]:
            if self.defer:
                self.submitted.append(fn)
                self.pending = concurrent.futures.Future()
                return self.pending
            return worker.submit(fn)

        def require_drone(self) -> Any:
            return self.drone

    thread = DeferredSubmitThread()
    controller = DroneController(cast(Any, thread), timeout=0.06)
    try:
        with pytest.raises(ControllerError, match="结果未知|超时|没有结果"):
            controller.hold()
        assert len(thread.submitted) == 1

        # 模拟 submit 已暂存但尚未执行，超时后迟到执行时必须跳过 factory。
        delayed = worker.submit(thread.submitted[0])
        delayed.result(timeout=1.0)
        assert hold_calls == [], "调用方 deadline 后迟到启动的工作项不得运行 factory"

        thread.defer = False
        controller.rtl()
        assert rtl_calls == ["rtl"], "迟到工作项收尾后应允许恢复动作"
    finally:
        if thread.pending is not None:
            thread.pending.cancel()
        worker.close()


def test_action_error_timeout_is_returned_as_unknown_sdk_timeout() -> None:
    """真实 MAVSDK 4.x ActionError(TIMEOUT) 要传播到 send_command 的结果字段。"""
    worker = CommandThread()

    class Action:
        def hold(self) -> None:
            raise ActionError(ActionResult.TIMEOUT, "fake")

    sdk_thread = MavsdkThread(reconnect=False)
    sdk_thread._drone = cast(Any, SimpleNamespace(action=Action()))
    sdk_thread.submit = worker.submit  # type: ignore[method-assign]
    try:
        result = sdk_thread.send_command(Command("hold"), timeout=0.5)
        assert not result.success
        assert result.data == {"result_unknown": True, "result": "TIMEOUT"}
    finally:
        worker.close()


def test_start_mission_reset_and_start_are_not_interleaved() -> None:
    """复位调用收尾到启动调用完成期间，另一个控制器不能插入动作。"""
    worker = CommandThread()
    calls: list[str] = []
    rewind_entered = threading.Event()
    release_rewind = threading.Event()
    competitor_attempting = threading.Event()

    class MissionRaw:
        def set_current_mission_item(self, _index: int) -> None:
            calls.append("rewind")
            rewind_entered.set()
            release_rewind.wait(timeout=5.0)
            calls.append("rewind_done")

        def start_mission(self) -> None:
            calls.append("start")

    class Action:
        def return_to_launch(self) -> None:
            calls.append("rtl")

    worker.drone = SimpleNamespace(mission_raw=MissionRaw(), action=Action())
    start_controller = DroneController(cast(Any, worker), timeout=1.0)
    other_controller = DroneController(cast(Any, worker), timeout=1.0)
    start_result: concurrent.futures.Future[ControllerError | None] = concurrent.futures.Future()
    rtl_result: concurrent.futures.Future[ControllerError | None] = concurrent.futures.Future()

    def start() -> None:
        try:
            start_controller.start_mission()
        except ControllerError as exc:
            start_result.set_result(exc)
        else:
            start_result.set_result(None)

    def rtl() -> None:
        competitor_attempting.set()
        try:
            other_controller.rtl()
        except ControllerError as exc:
            rtl_result.set_result(exc)
        else:
            rtl_result.set_result(None)

    start_caller = threading.Thread(target=start, daemon=True)
    try:
        start_caller.start()
        assert rewind_entered.wait(1.0), "未开始复位任务项"
        rtl_caller = threading.Thread(target=rtl, daemon=True)
        rtl_caller.start()
        assert competitor_attempting.wait(1.0)
        # 让另一调用进入门控等待后再放行复位调用。
        threading.Event().wait(0.02)
        release_rewind.set()

        assert start_result.result(timeout=1.0) is None
        assert rtl_result.result(timeout=1.0) is None
        start_caller.join(timeout=1.0)
        rtl_caller.join(timeout=1.0)
        assert not start_caller.is_alive() and not rtl_caller.is_alive()
        assert calls == ["rewind", "rewind_done", "start", "rtl"]
    finally:
        release_rewind.set()
        worker.close()
