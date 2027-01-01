"""End-to-end tests: a customer uses the support app in a real browser."""

import pytest
from playwright.sync_api import Page, expect

from e2e.fake_ollama import OUTAGE_WORD


@pytest.fixture(autouse=True)
def open_app(page: Page) -> None:
    # The first question loads the embedding model, which takes a few seconds
    page.set_default_timeout(30_000)
    expect.set_options(timeout=30_000)
    page.goto("/")


def log_in(page: Page, customer: str) -> None:
    page.get_by_role("combobox", name="Logged in as").click()
    page.get_by_role("option", name=customer).click()


def ask(page: Page, question: str) -> None:
    box = page.get_by_role("textbox", name="Ask about an order or the store policy")
    box.fill(question)
    box.press("Enter")


def test_order_question_is_answered_from_the_database(page: Page):
    ask(page, "Can I still return order 1042?")  # John Smith, the default customer
    expect(page.get_by_text("Return possible until 2026-11-09.")).to_be_visible()
    page.get_by_text("Agent steps (1)").click()
    expect(page.get_by_text("get_order")).to_be_visible()


def test_policy_question_is_answered_from_the_store_policy(page: Page):
    ask(page, "How long is the warranty?")
    expect(page.get_by_text("All electronic devices have a 24-month warranty.")).to_be_visible()


def test_dollar_amounts_are_shown_as_text(page: Page):
    # Streamlit reads the text between two $ signs as a math formula
    ask(page, "How much does delivery cost?")
    expect(page.get_by_text("costs $5. Delivery is free for orders over $70.")).to_be_visible()


def test_follow_up_question_uses_the_conversation(page: Page):
    ask(page, "How much did I pay in order 1042?")
    expect(page.get_by_text("Agent steps (1)")).to_have_count(1)
    ask(page, "And can I return it?")
    expect(page.get_by_text("Return possible until 2026-11-09.")).to_have_count(2)


def test_new_login_starts_a_new_conversation(page: Page):
    ask(page, "Can I still return order 1042?")
    expect(page.get_by_text("Return possible until 2026-11-09.")).to_be_visible()
    log_in(page, "Maria Garcia")
    expect(page.get_by_text("Return possible")).to_have_count(0)
    page.get_by_role("button", name="How long is the warranty?").click()
    expect(page.get_by_text("All electronic devices have a 24-month warranty.")).to_be_visible()


def test_another_customers_order_looks_missing(page: Page):
    log_in(page, "Maria Garcia")
    ask(page, "Can I still return order 1042?")
    expect(page.get_by_text("Order 1042 not found.")).to_be_visible()
    expect(page.get_by_text("Return possible")).to_have_count(0)


def test_model_outage_shows_a_clear_error(page: Page):
    ask(page, f"Is there an {OUTAGE_WORD}?")
    expect(page.get_by_text("API error 503: The language model is not available.")).to_be_visible()
