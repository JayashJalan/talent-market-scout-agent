from src.agent.config import get_settings
from src.agent.llm import TokenPacer, parse_rate_limit


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def test_parse_rate_limit_message():
    msg = (
        "Rate limit reached for model on tokens per minute (TPM): Limit 8000, Used 3640, "
        "Requested 4629. Please try again in 2.0175s. Need more tokens?"
    )
    assert parse_rate_limit(msg) == (8000, 2.0175)
    assert parse_rate_limit("Limit 100 ... try again in 787.5ms.")[1] == 0.7875
    assert parse_rate_limit("try again in 1m30.5s")[1] == 90.5
    assert parse_rate_limit("try again in 2ms")[1] == 0.002          # "2m" + "s" ki galti nahi honi chahiye
    assert parse_rate_limit("no hint here") == (None, None)


def test_pacer_waits_until_the_window_frees_up():
    clock = FakeClock()
    pacer = TokenPacer(clock=clock.now, sleep=clock.sleep)
    pacer.learn("m", 1000)
    budget = int(1000 * get_settings().llm.tpm_safety)
    assert pacer.acquire("m", budget - 10) == 0.0
    assert pacer.acquire("m", 100) == 60.0       # budget me jagah nahi; pehli entry 60s baad expire


def test_pacer_lets_small_requests_through_and_never_blocks_unknown_models():
    clock = FakeClock()
    pacer = TokenPacer(clock=clock.now, sleep=clock.sleep)
    pacer.learn("m", 1000)
    assert pacer.acquire("m", 100) == 0.0 and pacer.acquire("m", 100) == 0.0
    assert pacer.acquire("no-limit-model", 10**6) == 0.0   # config me limit nahi
    pacer.learn("big", 1000)
    assert pacer.acquire("big", 10**6) == 0.0              # oversized request khali window me jaa sakta hai