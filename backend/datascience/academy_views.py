"""HTTP API for the Data Science Academy.

Course content is public. Enrollment, examinations and submissions require an
account because they create a record attached to a learner. No endpoint awards
a credential merely because a page was opened: lesson progress, examination
results and reviewed capstones are checked from stored rows.
"""

from __future__ import annotations

from typing import Any

from django.db.models import Count
from django.shortcuts import get_object_or_404
from django.utils import timezone
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from datascience.views import DataScienceAPIView

from academy.models import CourseEnrollment, CourseSubmission, LessonProgress
from datascience import academy
from datascience.academy_serializers import (
    CourseSubmissionSerializer,
    EnrollmentCreateSerializer,
    EnrollmentSerializer,
    EnrollmentUpdateSerializer,
    ExamSubmitSerializer,
    WorkSubmissionSerializer,
)


def _bad(detail: str, code: int = status.HTTP_400_BAD_REQUEST) -> Response:
    return Response({"detail": detail}, status=code)


class AcademyCatalogueView(DataScienceAPIView):
    def get(self, request):
        counts = {level: 0 for level in academy.LEVELS}
        lessons = {level: 0 for level in academy.LEVELS}
        for course in academy.COURSES:
            counts[course["level"]] += 1
            lessons[course["level"]] += course["lesson_count"]
        return Response(
            {
                "course_count": len(academy.COURSES),
                "lesson_count": sum(course["lesson_count"] for course in academy.COURSES),
                "levels": academy.LEVELS,
                "level_labels": academy.LEVEL_LABELS,
                "counts_by_level": counts,
                "lessons_by_level": lessons,
                "tracks": academy.tracks(),
                "paths": len(academy.LEARNING_PATHS),
                "labs": len(academy.LABS),
                "specializations": len(academy.SPECIALIZATIONS),
                "certifications": len(academy.CERTIFICATIONS),
                "notes": [
                    "Every course has explicit prerequisites, lessons with knowledge checks, and an examination.",
                    "Advanced and expert courses require practical capstone work; completion records are not accredited qualifications.",
                ],
            }
        )


class AcademyCourseListView(DataScienceAPIView):
    def get(self, request):
        courses = academy.filter_courses(
            level=request.query_params.get("level") or None,
            track=request.query_params.get("track") or None,
            query=request.query_params.get("q") or None,
        )
        return Response(
            {
                "results": [academy.course_summary(course) for course in courses],
                "count": len(courses),
                "levels": academy.LEVELS,
                "tracks": academy.tracks(),
            }
        )


class AcademyCourseDetailView(DataScienceAPIView):
    def get(self, request, course_id):
        course = academy.find_course(course_id)
        if course is None:
            return _bad("That course does not exist.", status.HTTP_404_NOT_FOUND)
        return Response(academy.course_detail(course))


class AcademyLessonView(DataScienceAPIView):
    def get(self, request, course_id, lesson_id):
        course = academy.find_course(course_id)
        if course is None:
            return _bad("That course does not exist.", status.HTTP_404_NOT_FOUND)
        lesson = academy.find_lesson(course, lesson_id)
        if lesson is None:
            return _bad("That lesson does not exist.", status.HTTP_404_NOT_FOUND)
        index = course["lessons"].index(lesson)
        return Response(
            {
                "course": academy.course_summary(course),
                "lesson": lesson,
                "previous": course["lessons"][index - 1]["id"] if index > 0 else None,
                "next": course["lessons"][index + 1]["id"] if index + 1 < len(course["lessons"]) else None,
            }
        )


class ExamSubmitView(DataScienceAPIView):
    permission_classes = [IsAuthenticated]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "submissions"

    def post(self, request, course_id):
        course = academy.find_course(course_id)
        if course is None:
            return _bad("That course does not exist.", status.HTTP_404_NOT_FOUND)
        serializer = ExamSubmitSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        try:
            result = academy.grade_exam(course, serializer.validated_data["answers"])
        except ValueError as exc:
            return _bad(str(exc))
        submission = CourseSubmission.objects.create(
            user=request.user,
            course_id=course_id,
            kind=CourseSubmission.Kind.EXAM,
            title=course["exam"]["title"],
            payload={"answers": serializer.validated_data["answers"]},
            result=result,
            score=result["score"],
            passed=result["passed"],
            status=CourseSubmission.Status.PASSED if result["passed"] else CourseSubmission.Status.FAILED,
        )
        CourseEnrollment.objects.get_or_create(
            user=request.user, course_id=course_id, defaults={"status": "active"}
        )
        return Response(
            {
                "submission": CourseSubmissionSerializer(submission).data,
                "result": result,
            },
            status=status.HTTP_201_CREATED,
        )


class CourseSubmissionListCreateView(DataScienceAPIView):
    permission_classes = [IsAuthenticated]

    def get(self, request, course_id):
        course = academy.find_course(course_id)
        if course is None:
            return _bad("That course does not exist.", status.HTTP_404_NOT_FOUND)
        submissions = CourseSubmission.objects.filter(user=request.user, course_id=course_id)
        return Response(
            {
                "results": CourseSubmissionSerializer(submissions, many=True).data,
                "count": submissions.count(),
            }
        )

    def post(self, request, course_id):
        course = academy.find_course(course_id)
        if course is None:
            return _bad("That course does not exist.", status.HTTP_404_NOT_FOUND)
        serializer = WorkSubmissionSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        if data["kind"] == "capstone" and not course.get("capstone"):
            return _bad("This course has no capstone project.")
        submission = CourseSubmission.objects.create(
            user=request.user,
            course_id=course_id,
            kind=data["kind"],
            title=data["title"] or (
                course["capstone"]["title"] if data["kind"] == "capstone" and course.get("capstone") else course["title"]
            ),
            payload=data["payload"],
            result={
                "note": "Recorded for review. Written work is not auto-graded.",
                "rubric": (course.get("capstone") or {}).get("rubric", []),
            },
            status=CourseSubmission.Status.SUBMITTED,
        )
        return Response(
            CourseSubmissionSerializer(submission).data,
            status=status.HTTP_201_CREATED,
        )


class EnrollmentListCreateView(DataScienceAPIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        enrollments = CourseEnrollment.objects.filter(user=request.user)
        return Response(
            {
                "results": EnrollmentSerializer(enrollments, many=True).data,
                "count": enrollments.count(),
            }
        )

    def post(self, request):
        serializer = EnrollmentCreateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        course = academy.find_course(serializer.validated_data["course_id"])
        if course is None:
            return _bad("That course does not exist.", status.HTTP_404_NOT_FOUND)
        enrollment, created = CourseEnrollment.objects.get_or_create(
            user=request.user,
            course_id=course["id"],
            defaults={"status": CourseEnrollment.Status.ACTIVE},
        )
        return Response(
            EnrollmentSerializer(enrollment).data,
            status=status.HTTP_201_CREATED if created else status.HTTP_200_OK,
        )


class EnrollmentDetailView(DataScienceAPIView):
    permission_classes = [IsAuthenticated]

    def patch(self, request, pk):
        enrollment = get_object_or_404(CourseEnrollment, pk=pk, user=request.user)
        serializer = EnrollmentUpdateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        for field, value in serializer.validated_data.items():
            setattr(enrollment, field, value)
        if enrollment.status == CourseEnrollment.Status.COMPLETED and not enrollment.completed_at:
            enrollment.completed_at = timezone.now()
        enrollment.save()
        return Response(EnrollmentSerializer(enrollment).data)

    def delete(self, request, pk):
        enrollment = get_object_or_404(CourseEnrollment, pk=pk, user=request.user)
        enrollment.status = CourseEnrollment.Status.WITHDRAWN
        enrollment.save(update_fields=["status"])
        return Response(EnrollmentSerializer(enrollment).data)


def _completed_lessons(user, course_id: str) -> set[str]:
    return set(
        LessonProgress.objects.filter(user=user, course_id=course_id).values_list(
            "lesson_id", flat=True
        )
    )


def _best_exam(user, course_id: str):
    return (
        CourseSubmission.objects.filter(
            user=user, course_id=course_id, kind=CourseSubmission.Kind.EXAM
        )
        .order_by("-score", "-created_at")
        .first()
    )


def _capstone(user, course_id: str):
    return (
        CourseSubmission.objects.filter(
            user=user, course_id=course_id, kind=CourseSubmission.Kind.CAPSTONE
        )
        .order_by("-created_at")
        .first()
    )


def course_progress(user, course: dict) -> dict:
    completed = _completed_lessons(user, course["id"])
    lesson_ids = [lesson["id"] for lesson in course["lessons"]]
    completed_count = sum(1 for lesson_id in lesson_ids if lesson_id in completed)
    exam = _best_exam(user, course["id"])
    capstone = _capstone(user, course["id"])
    capstone_required = bool(course.get("capstone"))
    capstone_ok = not capstone_required or bool(capstone and capstone.passed)
    lessons_ok = completed_count == len(lesson_ids)
    exam_ok = bool(exam and exam.passed)
    next_lesson = next((lesson_id for lesson_id in lesson_ids if lesson_id not in completed), None)
    return {
        "course_id": course["id"],
        "title": course["title"],
        "level": course["level"],
        "lesson_count": len(lesson_ids),
        "completed_lessons": completed_count,
        "completion": completed_count / max(1, len(lesson_ids)),
        "next_lesson_id": next_lesson,
        "lessons_complete": lessons_ok,
        "exam": (
            {"score": exam.score, "passed": exam.passed, "submission_id": str(exam.pk)}
            if exam
            else None
        ),
        "exam_passed": exam_ok,
        "capstone_required": capstone_required,
        "capstone": (
            {
                "status": capstone.status,
                "passed": capstone.passed,
                "submission_id": str(capstone.pk),
            }
            if capstone
            else None
        ),
        "capstone_ok": capstone_ok,
        "course_complete": lessons_ok and exam_ok and capstone_ok,
    }


class AcademyProgressView(DataScienceAPIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        enrollments = CourseEnrollment.objects.filter(user=request.user).exclude(
            status=CourseEnrollment.Status.WITHDRAWN
        )
        rows = []
        for enrollment in enrollments:
            course = academy.find_course(enrollment.course_id)
            if course is None:
                continue
            rows.append(course_progress(request.user, course))
        return Response(
            {
                "results": rows,
                "enrolled": len(rows),
                "completed": sum(1 for row in rows if row["course_complete"]),
                "notes": [
                    "Course completion requires the lessons, the examination and the capstone where the course has one.",
                    "Progress is computed from stored lesson checks and graded submissions.",
                ],
            }
        )


class LabListView(DataScienceAPIView):
    def get(self, request):
        return Response({"results": academy.lab_catalogue(), "count": len(academy.LABS)})


class LabDetailView(DataScienceAPIView):
    def get(self, request, lab_id):
        lab = academy.find_lab(lab_id)
        if lab is None:
            return _bad("That laboratory does not exist.", status.HTTP_404_NOT_FOUND)
        return Response(lab)


class LabSubmissionView(DataScienceAPIView):
    permission_classes = [IsAuthenticated]

    def post(self, request, lab_id):
        lab = academy.find_lab(lab_id)
        if lab is None:
            return _bad("That laboratory does not exist.", status.HTTP_404_NOT_FOUND)
        serializer = WorkSubmissionSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        submission = CourseSubmission.objects.create(
            user=request.user,
            course_id=f"lab:{lab_id}",
            kind=CourseSubmission.Kind.LAB,
            title=data["title"] or lab["title"],
            payload=data["payload"],
            result={
                "note": "Recorded for rubric review. Laboratory deliverables are not auto-graded.",
                "evaluation": lab["evaluation"],
                "deliverables": lab["deliverables"],
            },
            status=CourseSubmission.Status.SUBMITTED,
        )
        return Response(
            CourseSubmissionSerializer(submission).data,
            status=status.HTTP_201_CREATED,
        )


class PathListView(DataScienceAPIView):
    def get(self, request):
        return Response({"results": academy.learning_path_catalogue()})


class SpecializationListView(DataScienceAPIView):
    def get(self, request):
        return Response({"results": academy.specialization_catalogue_full()})


class CertificationListView(DataScienceAPIView):
    def get(self, request):
        return Response(
            {
                "results": academy.certification_catalogue(),
                "disclaimer": "Completion badges are platform records, not accredited professional qualifications.",
            }
        )


_CERT_LABS = {
    "fundamentals": (["eda-investigation"], 1),
    "intermediate": (["statistical-testing", "business-intelligence"], 2),
    "advanced": (["causal-inference", "time-series"], 1),
    "expert-research": (["research-reproduction"], 1),
}


class CertificationStatusView(DataScienceAPIView):
    permission_classes = [IsAuthenticated]

    def get(self, request, cert_id):
        certification = next(
            (entry for entry in academy.CERTIFICATIONS if entry["id"] == cert_id), None
        )
        if certification is None:
            return _bad("That certification does not exist.", status.HTTP_404_NOT_FOUND)
        level = certification["level"]
        courses = [course for course in academy.COURSES if course["level"] == level]
        course_rows = [course_progress(request.user, course) for course in courses]
        lab_ids, required_labs = _CERT_LABS.get(cert_id, ([], 0))
        lab_rows = []
        for lab_id in lab_ids:
            passed = CourseSubmission.objects.filter(
                user=request.user,
                course_id=f"lab:{lab_id}",
                kind=CourseSubmission.Kind.LAB,
                passed=True,
            ).exists()
            submitted = CourseSubmission.objects.filter(
                user=request.user,
                course_id=f"lab:{lab_id}",
                kind=CourseSubmission.Kind.LAB,
            ).exists()
            lab_rows.append(
                {
                    "lab_id": lab_id,
                    "passed": passed,
                    "submitted": submitted,
                    "status": "passed" if passed else ("needs_review" if submitted else "not_submitted"),
                }
            )
        passed_labs = sum(1 for row in lab_rows if row["passed"])
        courses_complete = all(row["course_complete"] for row in course_rows)
        labs_complete = passed_labs >= required_labs
        eligible = courses_complete and labs_complete
        return Response(
            {
                "certification": certification,
                "eligible": eligible,
                "courses_complete": courses_complete,
                "labs_complete": labs_complete,
                "courses": course_rows,
                "labs": lab_rows,
                "missing_courses": [
                    row["course_id"] for row in course_rows if not row["course_complete"]
                ],
                "notes": [
                    "Certification is computed from stored, completed work; it cannot be claimed by opening a page.",
                    "A written capstone or laboratory is marked passed only after review.",
                    certification["disclaimer"],
                ],
            }
        )


class MySubmissionsView(DataScienceAPIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        submissions = CourseSubmission.objects.filter(user=request.user)[:200]
        return Response(
            {
                "results": CourseSubmissionSerializer(submissions, many=True).data,
                "count": len(submissions),
            }
        )