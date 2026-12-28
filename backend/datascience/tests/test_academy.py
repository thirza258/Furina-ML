"""Tests for the Data Science Academy catalogue and assessment API."""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import types
from pathlib import Path

from django.conf import settings
from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase
from rest_framework.test import APIClient

from academy.models import CourseEnrollment, CourseSubmission
from datascience import academy


class AcademyCatalogueTests(SimpleTestCase):
    def test_fifty_eight_courses_and_expected_levels(self):
        self.assertEqual(len(academy.COURSES), 58)
        self.assertEqual(sum(course["lesson_count"] for course in academy.COURSES), 654)
        counts = {level: 0 for level in academy.LEVELS}
        for course in academy.COURSES:
            counts[course["level"]] += 1
        self.assertEqual(counts, {"Fundamental": 12, "Intermediate": 12, "Advanced": 17, "Expert": 17})
        self.assertEqual(academy.find_course("numpy-fundamentals")["lesson_count"], 8)

    def test_machine_learning_expansion_courses(self):
        expansion = [
            "computer-vision",
            "recommendation-systems",
            "reinforcement-learning",
            "graph-machine-learning",
            "production-ml-engineering",
            "vector-search-retrieval",
            "language-models-from-scratch",
            "diffusion-generative-models",
        ]
        self.assertEqual([course["id"] for course in academy.COURSES[50:]], expansion)
        for course_id in expansion:
            course = academy.find_course(course_id)
            self.assertIn(course["level"], {"Advanced", "Expert"})
            self.assertTrue(course["assessment"]["requires_capstone"])
            self.assertTrue(course["capstone"]["deliverables"])
            self.assertTrue(course["capstone"]["rubric"])
            self.assertTrue(course["ethical_note"])
            self.assertTrue(course["notebook_authored"])
            for lesson in course["lessons"]:
                # Quiz options show definitions in full, so none may be cut short.
                self.assertFalse(any(option.endswith("…") for option in lesson["quiz"]["options"]), lesson["id"])
        specializations = {entry["id"]: entry["course_ids"] for entry in academy.SPECIALIZATIONS}
        self.assertEqual(specializations["machine-learning-engineering"], expansion[:5])
        self.assertEqual(specializations["generative-ai-retrieval"], expansion[5:])

    def test_quiz_text_keeps_acronyms_and_names(self):
        questions = {
            lesson["title"]: lesson["quiz"]["question"]
            for course in academy.COURSES
            for lesson in course["lessons"]
        }
        self.assertEqual(questions["VC dimension"], "Which statement best describes VC dimension?")
        self.assertEqual(questions["Q-learning and SARSA"], "Which statement best describes Q-learning and SARSA?")
        self.assertEqual(questions["Markov decision processes"], "Which statement best describes Markov decision processes?")
        self.assertEqual(questions["Residual networks"], "Which statement best describes residual networks?")

    def test_certifications_keep_their_original_courses(self):
        # Certifications list their courses, so adding a course at a level does
        # not change what an existing certification requires.
        expected = {"fundamentals": 12, "intermediate": 12, "advanced": 12, "expert-research": 14}
        by_id = {entry["id"]: entry for entry in academy.CERTIFICATIONS}
        for cert_id, size in expected.items():
            certification = by_id[cert_id]
            self.assertEqual(len(certification["course_ids"]), size)
            self.assertEqual(len(set(certification["course_ids"])), size)
            for course_id in certification["course_ids"]:
                self.assertEqual(academy.find_course(course_id)["level"], certification["level"])
        advanced = set(by_id["advanced"]["course_ids"])
        self.assertNotIn("computer-vision", advanced)
        self.assertNotIn("graph-machine-learning", set(by_id["expert-research"]["course_ids"]))

    def test_every_lesson_has_a_meaningful_check(self):
        for course in academy.COURSES:
            self.assertGreaterEqual(course["lesson_count"], 8)
            self.assertLessEqual(course["lesson_count"], 12)
            self.assertEqual(len(course["lessons"]), course["lesson_count"])
            self.assertTrue(course["outcomes"])
            self.assertTrue(course["references"])
            for lesson in course["lessons"]:
                self.assertEqual(len(lesson["quiz"]["options"]), 3)
                self.assertIn(lesson["quiz"]["correct_index"], range(3))
                self.assertTrue(lesson["quiz"]["explanation"])
                self.assertTrue(lesson["objectives"])
                self.assertTrue(lesson["sections"])
                self.assertTrue(lesson["practice"])
                self.assertTrue(lesson["notebook"]["path"].endswith(".ipynb"))

    def test_exam_reuses_lesson_checks_and_hides_answers(self):
        course = academy.COURSES[0]
        detail = academy.course_detail(course)
        self.assertLessEqual(len(detail["exam"]["questions"]), 10)
        self.assertGreaterEqual(len(detail["exam"]["questions"]), 1)
        for question in detail["exam"]["questions"]:
            self.assertNotIn("correct_index", question)
            self.assertNotIn("explanation", question)
        with_answers = academy.course_detail(course, include_exam_answers=True)
        self.assertIn("correct_index", with_answers["exam"]["questions"][0])

    def test_prerequisites_and_learning_paths_resolve(self):
        ids = {course["id"] for course in academy.COURSES}
        for course in academy.COURSES:
            for prerequisite in course["prerequisite_courses"]:
                self.assertIn(prerequisite, ids)
        self.assertEqual(len(academy.LEARNING_PATHS), 4)
        for path in academy.LEARNING_PATHS:
            for course_id in path["course_ids"]:
                self.assertIn(course_id, ids)
        for specialization in academy.SPECIALIZATIONS:
            for course_id in specialization["course_ids"]:
                self.assertIn(course_id, ids)
        self.assertEqual(len(academy.LABS), 10)
        self.assertEqual(len(academy.CERTIFICATIONS), 4)

    def test_notebooks_were_generated(self):
        root = Path(settings.BASE_DIR).parent / "notebooks"
        for course in academy.COURSES:
            self.assertTrue((root / course["notebook"]["path"]).is_file(), course["notebook"]["path"])
        for lab in academy.LABS:
            self.assertTrue((root / lab["starter_notebook"]).is_file(), lab["starter_notebook"])

    def test_hand_written_notebooks_have_exercises(self):
        root = Path(settings.BASE_DIR).parent / "notebooks"
        authored = [course for course in academy.COURSES if course["notebook_authored"]]
        builds = [course for course in academy.COURSES if course["from_scratch"]]
        # The machine learning courses ship hand-written labs; the rollout adds build notebooks
        # to the other courses batch by batch (docs/academy-rollout-status.md).
        self.assertGreaterEqual(len(authored), 5)
        self.assertGreaterEqual(len(builds), len(authored))
        paths = [(course["id"], course["notebook"]["path"]) for course in authored] + [
            (course["id"], course["from_scratch"]["notebook"]["path"]) for course in builds
        ]
        for course_id, path in paths:
            notebook = json.loads((root / path).read_text(encoding="utf-8"))
            self.assertEqual(notebook["metadata"]["furina"]["course"], course_id)
            self.assertLessEqual(notebook["metadata"]["furina"]["tier"], 2, path)
            sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
            # A stub is an exercise cell for the learner: it raises NotImplementedError under the ✍️ marker.
            stubs = [source for source in sources if "raise NotImplementedError" in source and "✍️ Your code here" in source]
            references = [
                cell for cell in notebook["cells"]
                if "reference" in cell.get("metadata", {}).get("tags", [])
            ]
            self.assertGreaterEqual(len(stubs), 5, path)
            self.assertEqual(len(stubs), len(references), path)
            self.assertTrue(all(not cell.get("outputs") for cell in notebook["cells"] if cell["cell_type"] == "code"))

    def test_detailed_courses_are_complete(self):
        # The machine learning courses are detailed from the start; every other course that has
        # gained a build project must be detailed to the same standard, and no course is half done.
        generic_example = "Take a small, real table"
        for course in academy.COURSES[50:]:
            self.assertIsNotNone(course["from_scratch"], course["id"])
        for course in academy.COURSES:
            if not course["from_scratch"]:
                with self.subTest(course=course["id"]):
                    self.assertTrue(all(lesson["code"] is None for lesson in course["lessons"]))
                    self.assertTrue(all(lesson["build_step"] is None for lesson in course["lessons"]))
                continue
            with self.subTest(course=course["id"]):
                lessons = course["lessons"]
                for lesson in lessons:
                    titles = [section["title"] for section in lesson["sections"]]
                    self.assertEqual(titles[0], "What it is")
                    self.assertEqual(titles[-2:], ["How it is used", "Common mistake"])
                    self.assertGreaterEqual(len(titles), 5, lesson["id"])     # at least 3 teaching sections
                    self.assertFalse(lesson["example"]["body"].startswith(generic_example), lesson["id"])
                    self.assertEqual(len(lesson["objectives"]), 3, lesson["id"])
                    self.assertTrue(3 <= len(lesson["practice"]) <= 4, lesson["id"])
                self.assertGreaterEqual(sum(1 for lesson in lessons if lesson["code"]), math.ceil(2 * len(lessons) / 3))
                self.assertGreaterEqual(sum(1 for lesson in lessons if lesson["build_step"]), math.ceil(len(lessons) / 2))
                if course["notebook_authored"]:
                    self.assertTrue(course["notebook"].get("description"))
                build = course["from_scratch"]
                self.assertEqual(build["notebook"]["path"], f"{course['id']}/build_from_scratch.ipynb")
                self.assertTrue(6 <= len(build["steps"]) <= 10)
                self.assertGreaterEqual(build["estimated_minutes"], 90)
                self.assertEqual([step["number"] for step in build["steps"]], list(range(1, len(build["steps"]) + 1)))
                for lesson in lessons:
                    if lesson["build_step"]:
                        step = build["steps"][lesson["build_step"]["number"] - 1]
                        self.assertEqual(lesson["build_step"]["title"], step["title"])

    def test_lesson_code_snippets_run(self):
        # Every snippet a lesson shows must run as printed and say something.
        for course in academy.COURSES:
            for lesson in course["lessons"]:
                if not lesson["code"]:
                    continue
                with self.subTest(course=course["id"], lesson=lesson["id"]):
                    output = io.StringIO()
                    # Run as a registered module, as a notebook cell or script would, so that
                    # dataclasses and pickling can find the snippet's module.
                    module = types.ModuleType("__snippet__")
                    sys.modules["__snippet__"] = module
                    try:
                        with contextlib.redirect_stdout(output):
                            exec(compile(lesson["code"]["source"], f"<{course['id']}/{lesson['id']}>", "exec"), module.__dict__)
                    finally:
                        sys.modules.pop("__snippet__", None)
                    self.assertTrue(output.getvalue().strip())

    def test_grading_is_exact_and_explains_each_question(self):
        course = academy.COURSES[0]
        answers = [question["correct_index"] for question in course["exam"]["questions"]]
        result = academy.grade_exam(course, answers)
        self.assertTrue(result["passed"])
        self.assertEqual(result["score"], 1.0)
        self.assertTrue(all(item["correct"] for item in result["questions"]))
        wrong = [
            (question["correct_index"] + 1) % len(question["options"])
            for question in course["exam"]["questions"]
        ]
        failed = academy.grade_exam(course, wrong)
        self.assertFalse(failed["passed"])
        self.assertTrue(all(not item["correct"] for item in failed["questions"]))


class AcademyApiTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.user = get_user_model().objects.create_user("student", password="a-secure-password-9")
        self.course = academy.COURSES[0]
        self.course_id = self.course["id"]

    def auth(self):
        self.client.force_authenticate(self.user)

    def test_catalogue_endpoint(self):
        response = self.client.get("/api/datascience/academy/")
        self.assertEqual(response.status_code, 200, response.content)
        payload = response.json()
        self.assertEqual(payload["course_count"], 58)
        self.assertEqual(payload["lesson_count"], 654)
        self.assertIn("Expert", payload["levels"])

    def test_course_list_filters(self):
        response = self.client.get("/api/datascience/academy/courses/?level=Expert&q=bayesian")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertGreaterEqual(payload["count"], 1)
        self.assertTrue(all(course["level"] == "Expert" for course in payload["results"]))

    def test_detailed_course_exposes_build_and_code(self):
        response = self.client.get("/api/datascience/academy/courses/computer-vision/")
        self.assertEqual(response.status_code, 200, response.content)
        course = response.json()
        self.assertTrue(course["has_from_scratch"])
        self.assertTrue(course["from_scratch"]["steps"])
        lesson = next(lesson for lesson in course["lessons"] if lesson["code"])
        payload = self.client.get(
            f"/api/datascience/academy/courses/computer-vision/lessons/{lesson['id']}/"
        ).json()
        self.assertEqual(payload["lesson"]["code"], lesson["code"])
        self.assertIn("build_step", payload["lesson"])

    def test_course_and_lesson_shape(self):
        response = self.client.get(f"/api/datascience/academy/courses/{self.course_id}/")
        self.assertEqual(response.status_code, 200, response.content)
        course = response.json()
        self.assertEqual(course["lesson_count"], self.course["lesson_count"])
        self.assertNotIn("correct_index", course["exam"]["questions"][0])
        lesson = course["lessons"][0]
        lesson_response = self.client.get(
            f"/api/datascience/academy/courses/{self.course_id}/lessons/{lesson['id']}/"
        )
        self.assertEqual(lesson_response.status_code, 200, lesson_response.content)
        payload = lesson_response.json()
        self.assertEqual(payload["lesson"]["id"], lesson["id"])
        self.assertIn("correct_index", payload["lesson"]["quiz"])
        self.assertIsNotNone(payload["next"])

    def test_exam_requires_sign_in(self):
        answers = [0] * len(self.course["exam"]["questions"])
        response = self.client.post(
            f"/api/datascience/academy/courses/{self.course_id}/exam/", {"answers": answers}, format="json"
        )
        self.assertIn(response.status_code, (401, 403))

    def test_exam_submission_is_graded_from_the_catalogue(self):
        self.auth()
        answers = [question["correct_index"] for question in self.course["exam"]["questions"]]
        response = self.client.post(
            f"/api/datascience/academy/courses/{self.course_id}/exam/", {"answers": answers}, format="json"
        )
        self.assertEqual(response.status_code, 201, response.content)
        payload = response.json()
        self.assertTrue(payload["result"]["passed"])
        self.assertEqual(payload["submission"]["score"], 1.0)
        self.assertEqual(CourseSubmission.objects.filter(user=self.user).count(), 1)
        self.assertTrue(CourseEnrollment.objects.filter(user=self.user, course_id=self.course_id).exists())
        progress = self.client.get("/api/datascience/academy/progress/")
        self.assertEqual(progress.status_code, 200)
        row = progress.json()["results"][0]
        self.assertTrue(row["exam_passed"])
        self.assertFalse(row["lessons_complete"])
        self.assertFalse(row["course_complete"])

    def test_exam_rejects_wrong_number_of_answers(self):
        self.auth()
        response = self.client.post(
            f"/api/datascience/academy/courses/{self.course_id}/exam/", {"answers": [0]}, format="json"
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("questions", response.json()["detail"])

    def test_enrollment_is_idempotent(self):
        self.auth()
        first = self.client.post("/api/datascience/academy/enrollments/", {"course_id": self.course_id}, format="json")
        self.assertEqual(first.status_code, 201, first.content)
        second = self.client.post("/api/datascience/academy/enrollments/", {"course_id": self.course_id}, format="json")
        self.assertEqual(second.status_code, 200, second.content)
        listing = self.client.get("/api/datascience/academy/enrollments/").json()
        self.assertEqual(listing["count"], 1)

    def test_unknown_course_is_404(self):
        self.assertEqual(
            self.client.get("/api/datascience/academy/courses/not-a-course/").status_code, 404
        )

    def test_lab_submission_is_recorded_for_review(self):
        self.auth()
        response = self.client.post(
            "/api/datascience/academy/labs/eda-investigation/submissions/",
            {"title": "My EDA lab", "payload": {"summary": "Explored the data and documented limits."}},
            format="json",
        )
        self.assertEqual(response.status_code, 201, response.content)
        submission = CourseSubmission.objects.get(user=self.user)
        self.assertEqual(submission.kind, CourseSubmission.Kind.LAB)
        self.assertEqual(submission.status, CourseSubmission.Status.SUBMITTED)
        self.assertIsNone(submission.passed)

    def test_certification_status_never_awards_prematurely(self):
        self.auth()
        response = self.client.get("/api/datascience/academy/certifications/fundamentals/status/")
        self.assertEqual(response.status_code, 200, response.content)
        payload = response.json()
        self.assertFalse(payload["eligible"])
        self.assertFalse(payload["courses_complete"])
        self.assertEqual(len(payload["courses"]), 12)
        self.assertIn(self.course_id, payload["missing_courses"])

    def test_learning_paths_and_specializations_include_courses(self):
        paths = self.client.get("/api/datascience/academy/paths/").json()["results"]
        self.assertEqual(len(paths), 4)
        self.assertTrue(all(path["courses"] for path in paths))
        specializations = self.client.get("/api/datascience/academy/specializations/").json()["results"]
        self.assertEqual(len(specializations), 8)
        for specialization in specializations:
            self.assertTrue(specialization["disclaimer"])