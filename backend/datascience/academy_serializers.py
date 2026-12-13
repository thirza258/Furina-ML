"""Serializers for the Data Science Academy endpoints."""

from __future__ import annotations

from rest_framework import serializers

from academy.models import CourseEnrollment, CourseSubmission


class EnrollmentSerializer(serializers.ModelSerializer):
    course_title = serializers.SerializerMethodField()

    class Meta:
        model = CourseEnrollment
        fields = [
            "id",
            "course_id",
            "course_title",
            "status",
            "last_lesson_id",
            "enrolled_at",
            "completed_at",
        ]
        read_only_fields = ["id", "course_title", "enrolled_at", "completed_at"]

    def get_course_title(self, obj) -> str | None:
        from datascience.academy import find_course

        course = find_course(obj.course_id)
        return course["title"] if course else None


class ExamSubmitSerializer(serializers.Serializer):
    answers = serializers.ListField(
        child=serializers.IntegerField(min_value=0), allow_empty=False
    )


class WorkSubmissionSerializer(serializers.Serializer):
    kind = serializers.ChoiceField(choices=["assignment", "capstone", "lab"], default="assignment")
    title = serializers.CharField(required=False, allow_blank=True, default="", max_length=255)
    payload = serializers.DictField(required=False, default=dict)

    def validate_payload(self, value):
        if len(str(value)) > 500_000:
            raise serializers.ValidationError("The submission is too large; attach a link or a notebook file instead.")
        return value


class CourseSubmissionSerializer(serializers.ModelSerializer):
    class Meta:
        model = CourseSubmission
        fields = [
            "id",
            "course_id",
            "kind",
            "title",
            "payload",
            "result",
            "score",
            "passed",
            "status",
            "created_at",
        ]
        read_only_fields = fields


class EnrollmentCreateSerializer(serializers.Serializer):
    course_id = serializers.CharField(max_length=96)


class EnrollmentUpdateSerializer(serializers.Serializer):
    status = serializers.ChoiceField(choices=["active", "completed", "withdrawn"], required=False)
    last_lesson_id = serializers.CharField(required=False, allow_blank=True, max_length=96)