"""The agent as a LangGraph graph: guard, read, score, prepare the next step."""

import re
from collections.abc import Callable
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agent.extract import Form, with_patterns

ATTACK = r"ignore (all|your|previous)|system prompt|^system:|mark this lead|you are now"
HOT, WARM = 70, 40  # points needed


class State(TypedDict, total=False):
    message: str
    company: str
    employees: int
    suspicious: bool
    form: Form
    score: int
    reasons: list[str]
    label: str
    next_step: str
    draft: str


def guard(s: State) -> State:
    """Messages come from strangers. Anything that gives orders to an AI goes to a person."""
    return {"suspicious": bool(re.search(ATTACK, s["message"].lower()))}


def score(s: State) -> State:
    """Clear points in normal code, so that the sales head can read and change them."""
    f = s["form"]
    budget, people = f.budget_inr or 0, f.people or 0
    rules = [
        (30, "asks for team training", f.wants_training),
        (30, "budget of ₹2 lakh or more", budget >= 200_000),
        (10, "small budget", 0 < budget < 200_000),
        (20, "wants to start soon", f.urgent),
        (10, "10 or more people", people >= 10),
        (10, "company with 100 or more staff", s["employees"] >= 100),
    ]
    hits = [(points, why) for points, why, true in rules if true]
    total = sum(points for points, _ in hits)
    return {
        "score": total,
        "reasons": [f"{why} (+{points})" for points, why in hits],
        "label": "HOT" if total >= HOT else "WARM" if total >= WARM else "COLD",
    }


def hot(s: State) -> State:
    f = s["form"]
    group = f"{f.people} people" if f.people else "your team"
    return {
        "next_step": f"Call {s['company']} today",
        "draft": f"Hello {s['company']} team,\n\nThank you for your message. We can plan the "
        f"training for {group}. Can we speak today or tomorrow to fix the topics and dates?",
    }


def warm(s: State) -> State:
    return {
        "next_step": "Send the course list, ask for budget and dates",
        "draft": f"Hello {s['company']} team,\n\nThank you for your message. I am attaching our "
        "course list. Which dates suit you, and is there a budget we should plan for?",
    }


def cold(s: State) -> State:
    return {
        "next_step": "Send the brochure",
        "draft": "Hello,\n\nThank you for your interest. Here is our brochure. "
        "Reply to this message if you have a question.",
    }


def review(s: State) -> State:
    return {
        "label": "REVIEW",
        "score": 0,
        "reasons": ["the message gives orders to an AI"],
        "next_step": "A person reads this message",
        "draft": "",
    }


def build(extract: Callable[[str], Form] = with_patterns):
    g = StateGraph(State)
    g.add_node("guard", guard)
    g.add_node("read_message", lambda s: {"form": extract(s["message"])})
    g.add_node("score_lead", score)
    for node in (hot, warm, cold, review):
        g.add_node(node.__name__, node)
        g.add_edge(node.__name__, END)
    g.add_edge(START, "guard")
    g.add_conditional_edges(
        "guard",
        lambda s: "review" if s["suspicious"] else "read_message",
        ["review", "read_message"],
    )
    g.add_edge("read_message", "score_lead")
    g.add_conditional_edges("score_lead", lambda s: s["label"].lower(), ["hot", "warm", "cold"])
    return g.compile()
