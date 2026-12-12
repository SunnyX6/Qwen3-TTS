from __future__ import annotations


class QwenTtsException(Exception):
    status_code = 500


class BadRequestException(QwenTtsException):
    status_code = 400


class NotFoundException(QwenTtsException):
    status_code = 404


class ConflictException(QwenTtsException):
    status_code = 409


class RequestCanceledException(ConflictException):
    pass


class ServiceUnavailableException(QwenTtsException):
    status_code = 503
