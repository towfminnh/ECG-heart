import httpx

from cardiovision.smoke import wait_ready


def test_readiness_retries_a_disconnected_socket_after_restart(monkeypatch):
    monkeypatch.setattr("cardiovision.smoke.sleep", lambda _seconds: None)
    outcomes = iter(["disconnect", 503, 200])

    def respond(request):
        outcome = next(outcomes)
        if outcome == "disconnect":
            raise httpx.RemoteProtocolError("peer closed the connection", request=request)
        return httpx.Response(outcome)

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(respond)) as client:
        wait_ready(client)
