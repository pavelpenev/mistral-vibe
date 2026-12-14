from __future__ import annotations

from vibe.acp.agent import _build_elicitation_schema
from vibe.questions import QuestionChoice, UserQuestion, UserQuestionRequest


def test_question_choice_titles_and_values() -> None:
    request = UserQuestionRequest(
        questions=[
            UserQuestion(
                question="Choose a format",
                options=[
                    QuestionChoice(label="Résumé", description="short"),
                    QuestionChoice(label="Résumé — short"),
                    QuestionChoice(label='"Résumé" — short'),
                ],
            ),
            UserQuestion(
                question="Which checks?",
                multi_select=True,
                options=[
                    QuestionChoice(label="Docs", description="Build the manual"),
                    QuestionChoice(label="Tests"),
                ],
            ),
        ]
    )
    schema = _build_elicitation_schema(request).model_dump(mode="json", by_alias=True)

    single_options = schema["properties"]["q0"]["oneOf"]
    multi_options = schema["properties"]["q1"]["items"]["anyOf"]
    assert [(option["const"], option["title"]) for option in single_options] == [
        ("Résumé", '"Résumé" — short'),
        ("Résumé — short", '"Résumé — short"'),
        ('"Résumé" — short', r'"\"Résumé\" — short"'),
    ]
    assert [(option["const"], option["title"]) for option in multi_options] == [
        ("Docs", "Docs — Build the manual"),
        ("Tests", "Tests"),
    ]
