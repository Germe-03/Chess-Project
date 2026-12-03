import base64
import builtins
import json
from io import BytesIO

import pytest
from PIL import Image

from Code import autoplay_background as background


class FakeTransport:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.sent = []

    def settimeout(self, timeout):
        self.timeout = timeout

    def send(self, message):
        self.sent.append(json.loads(message))

    def recv(self):
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return json.dumps(response)

    def close(self):
        pass


def test_cdp_ignores_events_and_increments_command_ids():
    transport = FakeTransport(
        [
            {"method": "Page.loadEventFired"},
            {"id": 1, "result": {"first": True}},
            {"id": 2, "result": {"second": True}},
        ]
    )
    connection = background.CDPConnection(transport)

    assert connection.call("First.method") == {"first": True}
    assert connection.call("Second.method") == {"second": True}
    assert [message["id"] for message in transport.sent] == [1, 2]


def test_cdp_protocol_error_and_disconnect_raise_runtime_error():
    protocol = background.CDPConnection(
        FakeTransport([{"id": 1, "error": {"message": "bad command"}}])
    )
    with pytest.raises(RuntimeError, match="bad command"):
        protocol.call("Fail.method")

    disconnected = background.CDPConnection(
        FakeTransport([OSError("connection closed")])
    )
    with pytest.raises(RuntimeError, match="getrennt"):
        disconnected.call("Any.method")


@pytest.mark.parametrize(
    ("screenshot_size", "dpr", "expected"),
    [
        ((1600, 1200), 2, (100, 75)),
        ((2400, 1800), 3, (200 / 3, 50)),
    ],
)
def test_screenshot_coordinates_scale_to_css_viewport(
    screenshot_size, dpr, expected
):
    assert background.screenshot_to_css(
        200, 150, screenshot_size, (800, 600), dpr
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("screenshot_size", "viewport_size"),
    [
        ((0, 600), (400, 300)),
        ((800, 0), (400, 300)),
        ((800, 600), (0, 300)),
        ((800, 600), (400, 0)),
    ],
)
def test_screenshot_coordinates_reject_zero_dimensions(
    screenshot_size, viewport_size
):
    with pytest.raises(ValueError):
        background.screenshot_to_css(
            0, 0, screenshot_size, viewport_size, 2
        )


def test_chrome_desktop_captures_and_clicks_without_os_mouse_libraries(monkeypatch):
    image_buffer = BytesIO()
    Image.new("RGB", (800, 600)).save(image_buffer, format="PNG")
    screenshot = base64.b64encode(image_buffer.getvalue()).decode("ascii")

    class FakeConnection:
        def __init__(self):
            self.calls = []

        def call(self, method, params=None):
            self.calls.append((method, params))
            if method == "Page.captureScreenshot":
                return {"data": screenshot}
            if method == "Runtime.evaluate":
                return {
                    "result": {
                        "value": {"dpr": 2, "width": 400, "height": 300}
                    }
                }
            return {}

    blocked = {"pyautogui", "pynput", "mouse", "pydirectinput"}
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert name.split(".")[0] not in blocked
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    connection = FakeConnection()
    desktop = background.ChromeDesktop(connection)

    image, offset = desktop.capture()
    assert image.size == (800, 600)
    assert offset == (0, 0)
    desktop.click(200, 150)

    mouse_events = [
        params
        for method, params in connection.calls
        if method == "Input.dispatchMouseEvent"
    ]
    assert [event["type"] for event in mouse_events] == [
        "mousePressed",
        "mouseReleased",
    ]
    assert [(event["x"], event["y"]) for event in mouse_events] == [
        (100, 75),
        (100, 75),
    ]


def test_connect_rejects_remote_host_before_importing_websocket(monkeypatch):
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert name != "websocket"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(RuntimeError, match="localhost"):
        background._connect(
            {"webSocketDebuggerUrl": "ws://192.0.2.10:9222/devtools/page/1"}
        )
