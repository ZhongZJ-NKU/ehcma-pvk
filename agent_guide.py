"""Guided setup for the agent page."""

import json
import os
import time

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QFont, QFontMetrics, QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
)



class AgentSettingsDialog(QDialog):
    """Compact editor for the parameters used by the initial analysis."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Agent settings")
        self.setStyleSheet(getattr(parent, "DIALOG_QSS", ""))
        self.setMinimumWidth(420)
        self.apply_values = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 16)
        layout.setSpacing(10)

        def add_row(label_text, widget):
            row = QHBoxLayout()
            label = QLabel(label_text, self)
            label.setMinimumWidth(170)
            row.addWidget(label)
            row.addWidget(widget, 1)
            layout.addLayout(row)
            return widget

        self.combo_fitting = add_row("Fitting model", QComboBox(self))
        self.combo_fitting.addItems(["GAM", "Linear"])
        checked = parent.btn_group_agent_fitting_type.checkedButton()
        if checked is not None and "linear" in checked.text().lower():
            self.combo_fitting.setCurrentText("Linear")

        self.spin_top_k = add_row("Substructure K", QSpinBox(self))
        self.spin_top_k.setRange(1, 1000)
        self.spin_top_k.setValue(parent.spn_agent_substructure_top_k.value())

        self.spin_pool = add_row("Pool size", QSpinBox(self))
        self.spin_pool.setRange(1, 1000)
        self.spin_pool.setValue(parent.spn_agent_pool_size.value())

        self.spin_max_rec = add_row("Max recommendations", QSpinBox(self))
        self.spin_max_rec.setRange(1, 1000)
        self.spin_max_rec.setValue(parent.spn_agent_max_rec.value())

        self.chk_thinking = QCheckBox("Thinking", self)
        self.chk_thinking.setChecked(parent.chk_agent_thinking.isChecked())
        layout.addWidget(self.chk_thinking)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addStretch(1)
        for text, handler in (("Start with these", self._apply),
                              ("Use current page values", self._keep),
                              ("Cancel", self.reject)):
            button = QPushButton(text, self)
            button.setMinimumHeight(32)
            button.clicked.connect(handler)
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.adjustSize()

    def _apply(self) -> None:
        self.apply_values = True
        self.accept()

    def _keep(self) -> None:
        self.apply_values = False
        self.accept()


class GuideDialog(QDialog):
    """Styled option dialog used by the guided setup."""

    def __init__(self, parent, question: str, options: list):
        super().__init__(parent)
        self.choice = str(options[0]) if options else ""
        self.setWindowTitle("Guided setup")
        self.setObjectName("guideDialog")
        style = (getattr(parent, "DIALOG_QSS", "")
                 + getattr(parent, "MESSAGE_BOX_QSS", ""))
        self.setStyleSheet(style + """
            QDialog#guideDialog { background-color: #1e2a44; }
            QDialog#guideDialog QLabel { color: #e8eef8;
                                         font-family: 'Consolas';
                                         font-size: 13px; }
            QDialog#guideDialog QPushButton {
                background-color: rgba(168, 208, 255, 0.45);
                color: #ffffff; border: none; border-radius: 8px;
                padding: 6px 18px; min-width: 70px;
                font-family: 'Consolas'; font-size: 13px; }
            QDialog#guideDialog QPushButton:hover {
                background-color: #4a9eff;
                border: 1px solid #9ed0ff; }
            QDialog#guideDialog QPushButton:pressed {
                background-color: #1b6bAA; }
        """)
        self.setFixedWidth(640)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 16, 24, 18)
        layout.setSpacing(10)


        label = QLabel(question, self)
        label.setObjectName("guideQuestion")
        label.setWordWrap(True)
        label.setMinimumWidth(560)
        layout.addWidget(label)
        metrics = QFontMetrics(QFont("Consolas", 13))
        for option in options:
            text = str(option)
            wrapped = self._wrap_text(text, metrics, 540)
            button = QPushButton(wrapped, self)
            lines = wrapped.count("\n") + 1
            button.setMinimumHeight(36 + 18 * (lines - 1))
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setToolTip(text)
            button.clicked.connect(
                lambda _=False, value=text: self._pick(value))
            layout.addWidget(button)
        self.adjustSize()

    @staticmethod
    def _wrap_text(text: str, metrics: QFontMetrics, max_width: int) -> str:
        words = text.split(" ")
        lines = []
        current = ""
        for word in words:
            candidate = word if not current else current + " " + word
            if metrics.horizontalAdvance(candidate) <= max_width:
                current = candidate
                continue
            if current:
                lines.append(current)
            current = word
        if current:
            lines.append(current)
        return "\n".join(lines)

    def _pick(self, text: str) -> None:
        self.choice = text
        self.accept()


class GuideMixin:
    """Agent guide flow mixed into the main window."""

    # ==================================================================
    # Guided setup
    # ==================================================================
    GUIDE_TIMEOUT = 100 * 60
    GUIDE_KIND_STEP = {"ml": "ml", "dl": "dl", "ranking": "ranking",
                       "shap": "analysis", "agent": "agent",
                       "merge": "merge"}

    def _reset_guide_session(self) -> None:
        self._guide_pending = None
        self._guide_active = False
        self._guide_initial_offered = False
        self._guide_user_cancelled = False
        self._guide_analysis_running = False
        self._guide_end_pending = False
        self._guide_closing = False
        self._guide_model_summary = False
        self._guide_summary_pending = False
        self._guide_summary_requested = False
        self._guide_finish_status = "DONE"
        self._guide_done_steps = set()
        self._guide_last_summary = ""

    def _init_guide(self) -> None:
        self._reset_guide_session()
        self._guide_init_payload = None
        self._guide_think_box = None

    # ---------------------------------------------------------- lifecycle
    def _guide_begin(self, init_payload) -> None:
        self._guide_init_payload = init_payload
        if not self._guide_environment()["api"]:
            self._notify("Guided setup needs API settings (key / base / model).",
                         "warning")
            self.append_state_log("warning")
            try:
                self.toggle_agent_settings()
            except Exception:
                pass
            self._guide_set_idle()
            return
        if not self._guide_active:
            self._reset_guide_session()
            self._guide_active = True
            self._close_guide_think_box()
            self._update_agent_busy()
            self._open_guide_think_box()
            self.agent_command_queue.put(("guide_start", None))
        elif init_payload is not None:
            self._notify("Guided setup is already running.", "warning")

    def _guide_force_idle(self) -> None:
        if (not getattr(self, "_guide_end_pending", False)
                and not getattr(self, "_guide_summary_pending", False)):
            return
        alive = bool(self.agent_process and self.agent_process.is_alive())
        deadline = getattr(self, "_guide_summary_deadline", 0)
        if getattr(self, "_guide_analysis_running", False) and alive:
            QTimer.singleShot(10000, self._guide_force_idle)
            return
        if (getattr(self, "_guide_summary_pending", False)
                and not getattr(self, "_guide_model_summary", False)):
            if alive and time.monotonic() < deadline:
                if not getattr(self, "_guide_summary_requested", False):
                    self._guide_summary_requested = True
                    self.agent_command_queue.put((
                        "guide_summary",
                        getattr(self, "_guide_finish_status", "DONE")))
                QTimer.singleShot(10000, self._guide_force_idle)
                return
        self._guide_end_pending = False
        self._guide_summary_pending = False
        status = getattr(self, "_guide_finish_status", "DONE")
        self.agent_command_queue.put(("guide_cancel", status))
        self._guide_show_result(status)
        self._guide_set_idle()

    def _guide_set_idle(self) -> None:
        self._guide_pending = None
        self._guide_watchdog_stop()
        self._close_guide_think_box()
        self.agent_timer.stop()
        self.is_agent_running = False
        self._set_task_idle(self.btn_agent_send, self.send_agent_message,
                            idle_text=None, idle_qss=self.AGENT_SEND_BUTTON_QSS,
                            icon=QIcon(":/icons/send"), icon_size=QSize(28, 28))
        self._update_agent_busy()

    def _begin_summary_wait(self, status: str) -> None:
        """Common state for every path that ends the guide with a summary."""
        self._guide_active = False
        self._guide_pending = None
        self._guide_watchdog_stop()
        self._guide_closing = True
        self._guide_summary_pending = True
        self._guide_summary_requested = False
        self._guide_finish_status = status
        self._guide_summary_deadline = time.monotonic() + 120
        self._guide_end_pending = True
        QTimer.singleShot(10000, self._guide_force_idle)

    def _guide_abort(self, reason: str, status: str = "CANCELLED") -> None:
        self.stk_main.setCurrentWidget(self.agent_page)
        self._update_agent_busy()
        self._notify(reason, "warning")
        self.append_state_log("warning")
        self._begin_summary_wait(status)
        self.agent_command_queue.put(("guide_summary", status))
        if (self.is_agent_running
                or getattr(self, "_guide_analysis_running", False)):
            return
        self._guide_set_idle()

    def _guide_show_result(self, status: str) -> None:
        """Always leave the user with a readable closing message."""
        env = self._guide_environment()
        model = self.cmb_agent_shap_model.currentText().strip()
        if not model:
            model = (f"{env['ml_models'][0]} (available, not selected)"
                     if env.get("ml_models") else "not selected")
        lines = [f"Model: {model}"]
        lines.append("Merged data: ready" if env["data"]
                     else "Merged data: missing (ml_inputs.csv)")
        lines.append("Raw data: ready" if env["raw"]
                     else "Raw data: missing (exp_data.csv, smiles.csv)")
        lines.append(f"ML models: {len(env['ml_models'])}"
                     if env["ml_models"] else "ML models: none")
        lines.append("ACIN weights: ready" if env["weights"]
                     else "ACIN weights: missing")
        lines.append("DL inputs: ready" if env.get("dl_data")
                     else "DL inputs: missing (dl_inputs.csv)")
        blockers = []
        if not env["data"]:
            blockers.append("merged data")
        if not env["raw"]:
            blockers.append("raw data")
        if not env["ml_models"]:
            blockers.append("ML model")
        if not env["weights"]:
            blockers.append("ACIN weights")
        if not env.get("dl_data") and not env["weights"]:
            blockers.append("DL inputs")
        messages = {
            "DEFERRED": "Guided setup paused. You can resume any step later "
                        "from the ML, Explore or Agent pages.",
            "DONE": "Guided setup finished.",
            "CANCELLED": "Guided setup cancelled. Completed steps are kept.",
            "DATA_MISSING": "Guided setup stopped: raw data is missing.",
            "FAILED": "Guided setup failed. Check the state log for details.",
        }
        if getattr(self, "_guide_active", False):
            return
        plain = messages.get(status, f"Guided setup ended ({status}).")
        if getattr(self, "_guide_model_summary", False):
            self._notify(plain, "warning" if status in {"FAILED", "DATA_MISSING"}
                         else "normal")
            return
        text = "[automatic summary] " + plain
        body = text + chr(10) + chr(10) + (chr(10) + chr(10)).join(
            f"- {line}" for line in lines)
        if blockers:
            body += chr(10) + chr(10) + "Blocker: " + ", ".join(blockers)
        actions = []
        if not env["raw"]:
            actions.append("Add exp_data.csv and smiles.csv, then merge")
        elif not env["data"]:
            actions.append("Run the Data merge")
        if not env["ml_models"]:
            actions.append("Train an ML model")
        if not env["weights"]:
            if env.get("dl_data"):
                actions.append("Run DL training to create acin_weights.csv")
            else:
                actions.append("Restore dl_inputs.csv (or acin_weights.csv)")
        if not env.get("exp", True):
            actions.append("Restore exp_data.csv for grouped CV")
        if actions:
            body += chr(10) + chr(10) + "Next actions:" + chr(10) + chr(10).join(
                f"- {action}" for action in actions)
        self._notify(text, "warning" if status in {"FAILED", "DATA_MISSING"}
                     else "normal")
        if getattr(self, "_guide_model_summary", False):
            return
        try:
            self.add_reply_message(body)
        except Exception:
            pass

    def _guide_finish(self, status: str) -> None:
        self.stk_main.setCurrentWidget(self.agent_page)
        self._guide_active = False
        self._guide_closing = False
        self._guide_end_pending = False
        has_summary = getattr(self, "_guide_model_summary", False)
        waiting = getattr(self, "_guide_summary_pending", False)
        self._guide_summary_pending = False
        self._guide_analysis_running = False
        if has_summary:
            pass
        elif waiting:
            QTimer.singleShot(1200, lambda: self._guide_show_result(status))
        else:
            self._guide_show_result(status)
        self._guide_set_idle()
        if status != "FAILED" or self.has_completed_initial_analysis:
            return
        self._notify("Guided setup unavailable.", "warning")
        weights = os.path.join(self.get_base_dir(), "acin_weights.csv")
        if not os.path.isfile(weights):
            self._notify("acin_weights.csv is missing - run DL training first.",
                         "error")
            return
        if self._guide_init_payload is None:
            return
        self.is_agent_running = True
        self.agent_timer.start(300)
        self._set_task_running(self.btn_agent_send, self.stop_agent,
                               running_text=None,
                               running_qss=self.AGENT_STOP_BUTTON_QSS,
                               icon=QIcon(":/icons/stop.svg"),
                               icon_size=QSize(18, 18))
        self.agent_command_queue.put(self._guide_init_payload)

    def _guide_handle_message(self, message: str) -> bool:
        if message.startswith("_tool:"):
            try:
                call = json.loads(message[6:])
                if self._guide_active or self._guide_pending:
                    self._show_guide_step(call.get("name", ""),
                                          call.get("args", ""))
                self._handle_guide_tool(call)
            except Exception as exc:  # noqa: BLE001
                self._notify(f"Guide tool failed: {exc}", "error")
                self._guide_task_failed(str(exc))
            return True
        if message.startswith("_guide_end:"):
            self._guide_end_pending = False
            self._guide_finish(message[len("_guide_end:"):].strip() or "DONE")
            return True
        if message.startswith("_guide_text:"):
            text = message[len("_guide_text:"):].strip()
            if (not self._guide_active
                    and not getattr(self, "_guide_closing", False)
                    and not getattr(self, "_guide_summary_pending", False)):
                return True
            if text:
                self._notify(text, "warning" if "error" in text.lower()
                             else "normal")
                lowered = text.lstrip().lower()
                summary_like = (lowered.startswith(
                    ("status:", "closing summary", "onboarding ", "guided setup "))
                    or ("selected model:" in text.lower()
                        and "environment:" in text.lower()))
                if (summary_like
                        or getattr(self, "_guide_closing", False)
                        or getattr(self, "_guide_summary_pending", False)):
                    summary = self._format_summary_text(text)
                    if summary and summary != getattr(
                            self, "_guide_last_summary", ""):
                        self._guide_last_summary = summary
                        self._guide_closing = False
                        self._guide_summary_pending = False
                        self._guide_model_summary = True
                        try:
                            self.add_reply_message(summary)
                        except Exception:
                            pass
                else:
                    self._append_guide_reasoning(text)
            return True
        return False

    # ------------------------------------------------------------ helpers
    def _open_guide_think_box(self) -> None:
        try:
            if self._guide_think_box is None:
                self._guide_think_box = self.add_think_box("")
                self._guide_think_box.append("Starting guided setup.\n")
        except Exception:
            pass

    _SUMMARY_LABELS = ("Status", "Selected model", "Environment",
                       "Completed steps", "Skipped or failed steps", "Skipped",
                       "Blockers", "Next actions")

    def _format_summary_text(self, text: str) -> str:
        import re
        pattern = r"\s+(?=(?:" + "|".join(self._SUMMARY_LABELS) + r"):)"
        text = re.sub(pattern, chr(10), text)
        text = text.replace(" - ", chr(10) + "- ")
        out = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if any(line.startswith(label + ":")
                   for label in self._SUMMARY_LABELS):
                out.append("")
            out.append(line)
        return chr(10).join(out).strip()

    def _append_guide_reasoning(self, text: str) -> None:
        box = getattr(self, "_guide_think_box", None)
        try:
            if box is None or not hasattr(box, "append"):
                box = self.add_think_box("")
                self._guide_think_box = box
            box.append(text + chr(10))
        except Exception:
            pass

    def _show_guide_step(self, name: str, arguments: str) -> None:
        try:
            box = self._guide_think_box
            if box is None or not hasattr(box, "append"):
                box = self.add_think_box("")
                self._guide_think_box = box
            box.append(f"Guide \u2192 {name}({arguments})\n")
        except Exception:
            pass
        self.append_state_log("normal")

    def _close_guide_think_box(self) -> None:
        box = getattr(self, "_guide_think_box", None)
        if box is not None and hasattr(box, "end_stream"):
            try:
                box.end_stream(auto_collapse=True)
            except Exception:
                pass
        self._guide_think_box = None

    def _guide_reply(self, payload: dict) -> None:
        if self.agent_command_queue is not None:
            self.agent_command_queue.put(("tool_result", payload))

    def _guide_ok(self, call_id, result=None) -> None:
        payload = {"id": call_id, "status": "done"}
        if result is not None:
            payload["result"] = result
        self._guide_reply(payload)

    def _guide_reject(self, call_id, reason: str) -> None:
        self._guide_reply({"id": call_id, "status": "rejected",
                           "reason": reason})

    def _guide_models(self, models_dir: str) -> list:
        from ml_training import list_models
        return list_models(models_dir)

    def _guide_environment(self) -> dict:
        base = self.get_base_dir()
        models_dir = os.path.join(base, "ml_models")
        dl_dir = os.path.join(base, "dl_models")
        models = [m["stem"] for m in self._guide_models(models_dir)] \
            if os.path.isdir(models_dir) else []
        return {
            "data": os.path.isfile(os.path.join(base, "ml_inputs.csv")),
            "raw": all(os.path.isfile(os.path.join(base, name))
                       for name in ("exp_data.csv", "smiles.csv")),
            "exp": os.path.isfile(os.path.join(base, "exp_data.csv")),
            "ml_models": models,
            "dl_models": sorted(os.listdir(dl_dir))
            if os.path.isdir(dl_dir) else [],
            "weights": os.path.isfile(os.path.join(base, "acin_weights.csv")),
            "dl_data": os.path.isfile(os.path.join(base, "dl_inputs.csv")),
            "api": bool(self.txt_agent_api_key.toPlainText().strip()
                        and self.txt_agent_base_url.toPlainText().strip()
                        and self.txt_agent_model_name.toPlainText().strip()),
        }

    def _guide_ask(self, question: str, options: list) -> str:
        dialog = GuideDialog(self, question, options)
        dialog.exec()
        return dialog.choice

    # ------------------------------------------------------- async tasks
    def _guide_wait(self, call_id, name: str, kind: str, page=None,
                    hint: str = "") -> None:
        self._guide_pending = {"id": call_id, "name": name, "kind": kind,
                               "since": time.monotonic(),
                               "timeout": self.GUIDE_TIMEOUT,
                               "waiters": []}
        if page is not None:
            self.stk_main.setCurrentWidget(page)
        if hint:
            self._notify(hint, "normal")
        self._guide_start_watchdog()

    def _guide_task_stopped(self, kind: str, message: str) -> None:
        pending = self._guide_pending
        if pending is None or pending.get("kind") != kind:
            return
        if kind in {"shap", "ranking"}:
            self._guide_watchdog_stop()
            self._guide_task_done({
                "step": self.GUIDE_KIND_STEP.get(kind, kind),
                "stopped": True,
            })
            return
        self._guide_abort(message, "CANCELLED")

    def _guide_task_failed(self, reason: str) -> None:
        pending = self._guide_pending
        if pending is None:
            return
        self._guide_pending = None
        self._guide_watchdog_stop()
        self._notify(f"Step failed: {reason}", "error")
        self.append_state_log("error")
        try:
            self.add_reply_message(f"Step failed: {reason}")
        except Exception:
            pass
        for target in [pending.get("id")] + pending.get("waiters", []):
            self._guide_reply({"id": target, "status": "failed",
                               "error": reason})

    def _guide_task_done(self, result=None) -> None:
        pending = self._guide_pending
        if pending is None:
            return
        self._guide_pending = None
        payload = result if result is not None else {}
        self._guide_ok(pending["id"], payload)
        for waiter in pending.get("waiters", []):
            self._guide_ok(waiter, payload)

    def _guide_step_finished(self, step: str) -> None:
        pending = self._guide_pending
        if pending is None:
            self._guide_done_steps.add(step)
            return
        kind = pending.get("kind")
        if kind is not None and self.GUIDE_KIND_STEP.get(kind, kind) != step:
            return
        if step == "agent":
            self._guide_analysis_running = False
            self._begin_summary_wait("DONE")
            self.agent_command_queue.put(("guide_summary", "DONE"))
            return
        self._guide_watchdog_stop()
        self._guide_task_done({"step": step})

    def _guide_take_done(self, kind: str) -> bool:
        step = self.GUIDE_KIND_STEP.get(kind, kind)
        if step in self._guide_done_steps:
            self._guide_done_steps.discard(step)
            return True
        return False

    def _guide_verify_ml_started(self) -> None:
        if self._guide_pending is None:
            return
        if not self.ml_timer.isActive():
            self._guide_task_failed("ML training did not start")

    def _guide_verify_dl_started(self) -> None:
        if self._guide_pending is None:
            return
        if not self.dl_timer.isActive():
            self._guide_task_failed("DL training did not start")

    def _guide_verify_ranking_started(self) -> None:
        pending = self._guide_pending
        if pending is None:
            return
        thread = getattr(self, "rank_thread_obj", None)
        if thread is not None and thread.isRunning():
            return
        if not pending.get("retry"):
            pending["retry"] = 1
            self._notify("Ranking did not start; retrying once.", "warning")
            self._last_ranking_error = ""
            self.start_ranking()
            QTimer.singleShot(500, self._guide_verify_ranking_started)
            return
        reason = getattr(self, "_last_ranking_error", "")
        self._guide_task_failed(
            f"ranking did not start after retry: {reason}" if reason
            else "ranking did not start after retry")

    def _guide_verify_analysis_started(self) -> None:
        pending = self._guide_pending
        if pending is None:
            return
        if self.GUIDE_KIND_STEP.get("shap") in self._guide_done_steps:
            return
        thread = getattr(self, "analysis_thread_obj", None)
        if thread is not None and thread.isRunning():
            return
        if not pending.get("retry"):
            pending["retry"] = 1
            self._notify("SHAP analysis did not start; retrying once.", "warning")
            self._last_analysis_error = ""
            self.start_analysis()
            QTimer.singleShot(500, self._guide_verify_analysis_started)
            return
        reason = getattr(self, "_last_analysis_error", "")
        self._guide_task_failed(
            f"SHAP analysis did not start after retry: {reason}" if reason
            else "SHAP analysis did not start after retry")

    def _guide_start_watchdog(self) -> None:
        timer = getattr(self, "_guide_watchdog_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setInterval(5000)
            timer.timeout.connect(self._guide_check_timeout)
            self._guide_watchdog_timer = timer
        timer.start()

    def _guide_watchdog_stop(self) -> None:
        timer = getattr(self, "_guide_watchdog_timer", None)
        if timer is not None:
            timer.stop()

    def _guide_check_timeout(self) -> None:
        pending = self._guide_pending
        if pending is None:
            self._guide_watchdog_stop()
            return
        elapsed = time.monotonic() - pending.get("since", time.monotonic())
        if elapsed < pending.get("timeout", self.GUIDE_TIMEOUT):
            return
        self._guide_pending = None
        self._guide_watchdog_stop()
        for target in [pending.get("id")] + pending.get("waiters", []):
            self._guide_reply({"id": target, "status": "timeout",
                               "kind": pending.get("kind")})

    # ---------------------------------------------------------- defaults
    def _guide_apply_ml_defaults(self) -> None:
        widget = getattr(self, "algorithm_list_widget", None)
        if widget is not None:
            for index in range(widget.count()):
                widget.item(index).setCheckState(Qt.Checked)
        self.dsp_ml_split.setValue(0.75)
        self.spn_ml_seed.setValue(42)
        self.spn_ml_iterations.setValue(50)
        self.spn_ml_init_points.setValue(10)
        self.cmb_ml_cv.setCurrentText("Random")
        self.cmb_ml_metric.setCurrentText("R2")

    def _guide_apply_dl_defaults(self) -> None:
        self.spn_dl_epochs.setValue(1000)
        self.spn_dl_early_stop.setValue(40)
        self.spn_dl_batch.setValue(32)
        self.dsp_dl_learning_rate.setValue(0.001)
        self.dsp_dl_dropout.setValue(0.3)
        self.dsp_dl_split.setValue(0.75)
        self.spn_dl_seed.setValue(42)
        self.cmb_dl_device.setCurrentText("Auto")

    # ------------------------------------------------------ model picker
    def _guide_model_options(self) -> list:
        models_dir = os.path.join(self.get_base_dir(), "ml_models")
        ranked = []
        for info in self._guide_models(models_dir):
            try:
                r2 = float(info.get("R2", 0.0))
            except (TypeError, ValueError):
                r2 = 0.0
            ranked.append((r2, info.get("stem", "")))
        ranked.sort(key=lambda item: item[0], reverse=True)
        options = []
        for index, (r2, stem) in enumerate(ranked):
            mark = "\u2605 " if index == 0 else "   "
            suffix = " (best)" if index == 0 else ""
            options.append(f"{mark}{stem}  \u00b7  R\u00b2 {r2:.3f}{suffix}")
        return options

    def _guide_is_model_list(self, options: list) -> bool:
        stems = {info.get("stem", "") for info in self._guide_models(
            os.path.join(self.get_base_dir(), "ml_models"))}
        return sum(1 for option in options or []
                   if any(stem and stem in str(option) for stem in stems)) >= 2

    def _guide_ask_model(self, options: list) -> str:
        dialog = QDialog(self)
        dialog.setWindowTitle("Guided setup")
        dialog.setStyleSheet(self.DIALOG_QSS)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)
        label = QLabel("Which ML model should we analyze during this guided setup?",
                       dialog)
        label.setWordWrap(True)
        layout.addWidget(label)
        combo = QComboBox(dialog)
        combo.addItems([str(option) for option in options])
        combo.setMinimumWidth(420)
        layout.addWidget(combo)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel,
                                   dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.Accepted:
            return ""
        text = combo.currentText().split("  \u00b7")[0]
        return text.replace("\u2605", "").strip()

    def start_guide_from_home(self) -> None:
        """Open the Agent page and press Send in one click."""
        self.stk_main.setCurrentWidget(self.agent_page)
        QTimer.singleShot(0, lambda: self.send_agent_message(allow_empty=True))

    def _maybe_abort_guide_for_molcalc(self) -> None:
        if not (self._guide_active or self._guide_pending):
            return
        self._guide_abort(
            "MolCalc started: molecule calculation can take hours to days, so "
            "the guided setup stops here. Run the guide again after it finishes.")

    # ------------------------------------------------------ tool handler
    def _handle_guide_tool(self, payload: dict) -> None:
        name = payload.get("name")
        call_id = payload.get("id")
        try:
            args = json.loads(payload.get("args") or "{}")
        except json.JSONDecodeError:
            args = {}

        if not self._guide_active:
            if name == "finish_guide":
                self._guide_ok(call_id)
            else:
                self._guide_reject(call_id, "guide is not active")
                self.agent_command_queue.put(("guide_cancel", None))
            return

        env = self._guide_environment()
        pages = {"data": self.pg_data, "ml": self.pg_ml, "dl": self.pg_dl,
                 "eval": self.pg_eval, "agent": self.pg_agent,
                 "explore": self.pg_rank}
        guards = {
            "run_ml_training": (env["data"], "merged data is missing"),
            "run_dl_training": (
                env["data"] and env["dl_data"],
                "dl_inputs.csv is missing; run the Data merge first"),
            "run_ranking": (env["weights"], "acin_weights.csv is missing"),
            "run_shap_analysis": (bool(env["ml_models"]),
                                  "no trained ML model"),
            "select_ml_model": (bool(env["ml_models"]),
                                "no trained ML model"),
            "start_initial_analysis": (
                env["data"] and env["weights"] and bool(env["ml_models"]),
                "data, weights and an ML model are required"),
        }
        if name == "wait_for_task":
            required = {
                "merge": (env["raw"], "raw data is missing"),
                "ml": (env["data"], "merged data is missing"),
                "dl": (env["data"], "merged data is missing"),
                "ranking": (env["weights"], "acin_weights.csv is missing"),
                "shap": (bool(env["ml_models"]), "no trained ML model"),
            }.get(str(args.get("kind", "")))
            if required is not None and not required[0]:
                self._guide_reject(call_id, required[1])
                return
        guard = guards.get(name)
        if guard is not None and not guard[0]:
            self._guide_reject(call_id, guard[1])
            return

        async_tools = {"run_ml_training", "run_dl_training",
                       "run_ranking", "run_shap_analysis",
                       "start_initial_analysis"}
        if name in async_tools and self._guide_pending is not None:
            self._guide_reject(call_id, "another task is already pending")
            return

        if name == "check_environment":
            self._guide_ok(call_id, env)
            if (not env["weights"] and not env.get("dl_data")
                    and not env["raw"]):
                self._guide_abort(
                    "Cannot prepare ACIN weights: acin_weights.csv, "
                    "dl_inputs.csv and raw data are all missing. Restore one of "
                    "them, then run the guide again.")
                return
            if not env["raw"] and not env["data"]:
                self._guide_abort(
                    "Raw data is missing: exp_data.csv and smiles.csv are "
                    "required. Load them on the Data page, then run the guide "
                    "again.", "DATA_MISSING")
        elif name == "open_page":
            page = pages.get(str(args.get("page", "")))
            if page is None:
                self._guide_reject(call_id, "unknown page")
            else:
                self.stk_main.setCurrentWidget(page)
                self._guide_ok(call_id)
        elif name == "set_ranking_top_k":
            self.spn_rank_top_k.setValue(int(args.get("k", 100)))
            self._guide_ok(call_id)
        elif name == "ask_user":
            options = args.get("options", [])
            if self._guide_is_model_list(options):
                model = self._guide_ask_model(self._guide_model_options())
                if not model:
                    self._guide_user_cancelled = True
                    self._guide_abort(
                        "Guided setup cancelled: no ML model was selected.")
                    return
                self._guide_ok(call_id, model)
                return
            question = str(args.get("question", ""))
            lowered_q = question.lower()
            if "settings" in lowered_q and "agent" in lowered_q:
                options = ["Review and change settings",
                           "Use current settings and continue"]
            if "initial analysis" in question.lower():
                self._guide_initial_offered = True
                self.stk_main.setCurrentWidget(self.agent_page)
            choice = self._guide_ask(question, options)
            if choice.lower().startswith("cancel"):
                self._guide_user_cancelled = True
                self._guide_abort("Guided setup cancelled by the user.")
                return
            page = pages.get(str(args.get("page", "")))
            affirmative = choice.lower().startswith(
                ("yes", "show", "go", "open", "continue"))
            if page is not None and affirmative:
                self.stk_main.setCurrentWidget(page)
            if page is self.pg_data and not affirmative:
                self._guide_user_cancelled = True
                self._guide_abort(
                    "Merging is required before training and analysis; "
                    "guided setup stopped. Run the Data merge, then start the "
                    "guide again.")
                return
            self._guide_ok(call_id, choice)
        elif name == "ask_training_mode":
            if not env["data"]:
                self._guide_reject(
                    call_id,
                    "merged data is missing; merge the datasets before training")
                return
            kind = str(args.get("kind", "dl")).upper()
            kind = kind if kind in {"ML", "DL"} else "DL"
            if kind == "DL" and (env["weights"] or env["dl_models"]):
                self._guide_ok(call_id, "existing")
                return
            if kind == "DL" and not env["dl_data"]:
                self._guide_reject(
                    call_id,
                    "dl_inputs.csv is missing; merge the datasets before "
                    "training DL (or restore acin_weights.csv)")
                return
            options = [
                f"Use default parameters and train the {kind} model now",
                f"Open the {kind} page so I can configure and train manually",
                "Stop the guided setup",
            ]
            choice = self._guide_ask(
                f"How would you like to train the {kind} model?", options)
            if choice.startswith("Use default"):
                mode = "defaults"
            elif choice.startswith("Open"):
                mode = "manual"
            else:
                self._guide_user_cancelled = True
                self._guide_abort("Guided setup stopped by the user.")
                return
            if mode in {"defaults", "manual"}:
                self.stk_main.setCurrentWidget(
                    self.pg_ml if kind == "ML" else self.pg_dl)
            self._guide_ok(call_id, mode)
        elif name == "select_ml_model":
            options = self._guide_model_options()
            if not options:
                self._guide_reject(call_id, "no trained ML model")
                return
            model = self._guide_ask_model(options)
            if not model:
                self._guide_user_cancelled = True
                self._guide_abort(
                    "Guided setup cancelled: no ML model was selected.")
                return
            self.cmb_agent_shap_model.setCurrentText(model)
            self._guide_ok(call_id, model)
        elif name == "configure_agent_settings":
            dialog = AgentSettingsDialog(self)
            if dialog.exec() != QDialog.Accepted:
                self._guide_user_cancelled = True
                self._guide_abort("Guided setup cancelled by the user.")
                return
            if dialog.apply_values:
                self.chk_agent_gam.setChecked(
                    dialog.combo_fitting.currentText() == "GAM")
                self.chk_agent_linear.setChecked(
                    dialog.combo_fitting.currentText() == "Linear")
                self.spn_agent_substructure_top_k.setValue(
                    dialog.spin_top_k.value())
                self.spn_agent_pool_size.setValue(dialog.spin_pool.value())
                self.spn_agent_max_rec.setValue(dialog.spin_max_rec.value())
                self.chk_agent_thinking.setChecked(
                    dialog.chk_thinking.isChecked())
            self._guide_ok(call_id, {
                "fitting": dialog.combo_fitting.currentText(),
                "top_k": self.spn_agent_substructure_top_k.value(),
                "pool": self.spn_agent_pool_size.value(),
                "max_rec": self.spn_agent_max_rec.value(),
                "thinking": self.chk_agent_thinking.isChecked(),
            })
        elif name == "stop_task":
            kind = str(args.get("kind", ""))
            stoppers = {"ml": self.stop_ml_training,
                        "dl": self.stop_dl_training,
                        "ranking": self.stop_ranking,
                        "shap": self.stop_analysis}
            action = stoppers.get(kind)
            if action is None:
                self._guide_reject(call_id, "unknown task kind")
                return
            try:
                action()
            except Exception as exc:  # noqa: BLE001
                self._guide_reject(call_id, f"could not stop {kind}: {exc}")
                return
            self._guide_ok(call_id, {"stopped": kind})
        elif name == "wait_for_task":
            kind = str(args.get("kind", ""))
            pending = self._guide_pending
            if pending is not None and not self._guide_take_done(kind):
                if pending.get("kind") == kind:
                    pending.setdefault("waiters", []).append(call_id)
                else:
                    self._guide_reject(
                        call_id,
                        f"another task ({pending.get('kind')}) is already pending")
                return
            if (kind in {"ml", "dl", "ranking", "shap", "merge"}
                    and self._guide_take_done(kind)):
                self._guide_ok(call_id, {"step": kind})
                return
            if kind not in {"ml", "dl", "ranking", "shap", "merge"}:
                self._guide_reject(call_id, "unknown task kind")
                return
            hint = "Load the raw data, then click MERGE." if kind == "merge" else ""
            page = self.pg_data if kind == "merge" else None
            self._guide_wait(call_id, name, kind, page, hint)
        elif name == "run_ml_training":
            if args.get("use_defaults", True):
                self._guide_apply_ml_defaults()
            cv_scheme = self.cmb_ml_cv.currentText().strip()
            if cv_scheme != "Random" and not env["exp"]:
                self._guide_reject(
                    call_id,
                    "exp_data.csv is missing; Composition, Pair and LOMO CV "
                    "need it. Switch to Random or restore the file.")
                return
            self._guide_wait(call_id, name, "ml", self.pg_ml)
            self.start_ml_training()
            QTimer.singleShot(200, self._guide_verify_ml_started)
        elif name == "run_dl_training":
            if args.get("use_defaults", True):
                self._guide_apply_dl_defaults()
            self._guide_wait(call_id, name, "dl", self.pg_dl)
            self.start_dl_training()
            QTimer.singleShot(200, self._guide_verify_dl_started)
        elif name == "run_ranking":
            self._guide_wait(call_id, name, "ranking", self.pg_rank)
            self.start_ranking()
            QTimer.singleShot(200, self._guide_verify_ranking_started)
        elif name == "run_shap_analysis":
            models = env["ml_models"]
            model = str(args.get("model", "")) or (models[0] if models else "")
            if model not in models:
                self._guide_reject(call_id, "unknown ML model")
                return
            self.cmb_eval_shap_model.setCurrentText(model)
            self.chk_eval_gam.setChecked(True)
            self._guide_wait(call_id, name, "shap", self.pg_eval)
            self.start_analysis()
            QTimer.singleShot(300, self._guide_verify_analysis_started)
        elif name == "start_initial_analysis":
            self._guide_initial_offered = True
            if self._guide_think_box is not None:
                self.current_think_box = self._guide_think_box
            model = str(args.get("model", ""))
            if model:
                self.cmb_agent_shap_model.setCurrentText(model)
            init_payload = self._agent_init_payload()
            if init_payload is None:
                self._guide_reject(call_id, "no ML model available")
                return
            self._guide_analysis_running = True
            self._guide_wait(call_id, name, "agent", self.agent_page)
            self.agent_command_queue.put(init_payload)
        elif name == "finish_guide":
            status = str(args.get("status", "DONE")).upper()
            if status == "CANCELLED" and not self._guide_user_cancelled:
                self._guide_reject(
                    call_id,
                    "the user has not cancelled; skipping a step is not a "
                    "cancellation")
                return
            if (status in {"DONE", "DEFERRED"}
                    and not self._guide_initial_offered):
                self._guide_reject(
                    call_id,
                    "the initial analysis has not been offered yet; skipping "
                    "SHAP or ranking does not end the guide")
                return
            self._guide_ok(call_id, {"status": status})
            self._begin_summary_wait(status)
        else:
            self._guide_reject(call_id, "unknown tool")
