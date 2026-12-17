from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from cardiovision.store import QuotaExceeded


def test_key_lifecycle_and_restart(make_store):
    store = make_store()
    store.initialize()
    tenant = store.create_organization("Lab A")
    app = store.create_application(tenant, "Client")
    key_id, secret = store.issue_key(app, ("usage:read",))

    restarted = make_store()
    restarted.initialize()
    principal = restarted.authenticate(secret)
    assert principal.tenant == tenant
    assert principal.scopes == {"usage:read"}
    assert restarted.revoke_key(key_id)
    assert restarted.authenticate(secret) is None
    assert restarted.authenticate("random") is None


def test_one_remaining_slot_is_reserved_once(make_store):
    store = make_store(minute_limit=1, daily_limit=1)
    store.initialize()
    tenant = store.create_organization("Lab A")
    barrier = Barrier(2)

    def reserve():
        barrier.wait(timeout=5)
        try:
            store.reserve(tenant, lambda: 61)
        except QuotaExceeded as error:
            return error.retry_after
        return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(lambda _: reserve(), range(2)))
    assert outcomes.count(None) == 1
    assert outcomes.count(86339) == 1
    assert store.usage(tenant, 61)["reserved_requests"] == 1


def test_fixed_utc_limits_and_rejections_do_not_reserve_capacity(make_store):
    store = make_store(minute_limit=1, daily_limit=2)
    store.initialize()
    tenant = store.create_organization("Lab A")
    store.reserve(tenant, lambda: 86339)
    with pytest.raises(QuotaExceeded) as rate_limited:
        store.reserve(tenant, lambda: 86339)
    assert rate_limited.value.retry_after == 1
    store.reserve(tenant, lambda: 86340)
    with pytest.raises(QuotaExceeded) as quota_limited:
        store.reserve(tenant, lambda: 86341)
    assert quota_limited.value.retry_after == 59
    assert store.usage(tenant, 86399)["reserved_requests"] == 2
    store.reserve(tenant, lambda: 86400)
    assert store.usage(tenant, 86400)["reserved_requests"] == 1


def test_outcome_stays_with_the_reservation_day(make_store):
    store = make_store()
    store.initialize()
    tenant = store.create_organization("Lab A")
    reservation = store.reserve(tenant, lambda: 86399)
    store.finish(reservation, "success", 1, "revision")
    assert store.usage(tenant, 86399)["successful_requests"] == 1
    assert store.usage(tenant, 86400)["successful_requests"] == 0


def test_repeated_finalization_does_not_count_success_twice(make_store):
    store = make_store()
    store.initialize()
    tenant = store.create_organization("Lab A")
    reservation = store.reserve(tenant, lambda: 61)
    store.finish(reservation, "success", 1, "revision")
    store.finish(reservation, "success", 1, "revision")
    assert store.usage(tenant, 61)["successful_requests"] == 1
