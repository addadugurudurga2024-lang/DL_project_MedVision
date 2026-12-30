"""
MedVision AI — M3 Authentication & Researcher Account Routes
Location: backend/app/routes/auth.py
"""

from typing import Optional

from fastapi import APIRouter, Depends, Header, status

from backend.app.core.config import Settings
from backend.app.core.dependencies import (
    get_app_settings,
    get_auth_service,
    require_authenticated_user,
)
from backend.app.schemas.auth import (
    AuthStatusResponse,
    AuthTokenResponse,
    LoginRequest,
    RegisterRequest,
    UserProfileSchema,
)
from backend.app.schemas.common import ErrorResponse
from backend.app.services.auth_service import AuthService, AuthenticatedUser

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication & Access Control"])


@router.get(
    "/status",
    response_model=AuthStatusResponse,
    summary="Check Authentication Policy & Current Session State",
)
async def auth_status(
    authorization: Optional[str] = Header(default=None),
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthStatusResponse:
    """Safely report whether authentication is enforced and whether current Bearer token is valid."""
    user_schema = None
    authenticated = False
    if authorization:
        try:
            user = await auth_service.resolve_bearer_header(authorization, require_auth=False)
            if user.is_authenticated and user.user_id:
                authenticated = True
                user_schema = UserProfileSchema(
                    user_id=user.user_id,
                    username=user.username,
                    email=user.email,
                    role=user.role,
                    created_at=user.created_at,
                )
        except Exception:
            authenticated = False
            user_schema = None

    return AuthStatusResponse(
        auth_required=settings.auth_required,
        environment=settings.environment,
        authenticated=authenticated,
        user=user_schema,
    )


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_409_CONFLICT: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponse},
    },
    summary="Register Researcher Account",
)
async def register_account(
    payload: RegisterRequest,
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthTokenResponse:
    result = await auth_service.register_user(
        username=payload.username,
        email=payload.email,
        password=payload.password,
    )
    return AuthTokenResponse(**result)


@router.post(
    "/login",
    response_model=AuthTokenResponse,
    responses={
        status.HTTP_401_UNAUTHORIZED: {"model": ErrorResponse},
        status.HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponse},
    },
    summary="Authenticate Researcher & Issue Bearer JWT",
)
async def login_account(
    payload: LoginRequest,
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthTokenResponse:
    result = await auth_service.authenticate_user(
        identifier=payload.identifier,
        password=payload.password,
    )
    return AuthTokenResponse(**result)


@router.get(
    "/me",
    response_model=UserProfileSchema,
    responses={status.HTTP_401_UNAUTHORIZED: {"model": ErrorResponse}},
    summary="Get Authenticated Researcher Profile",
)
async def current_profile(
    user: AuthenticatedUser = Depends(require_authenticated_user),
) -> UserProfileSchema:
    return UserProfileSchema(
        user_id=str(user.user_id),
        username=user.username,
        email=user.email,
        role=user.role,
        created_at=user.created_at,
    )


@router.post(
    "/logout",
    summary="Stateless Session Logout Guidance",
)
async def logout_account() -> dict:
    """Stateless JWT clients discard the local Bearer token upon logout."""
    return {"status": "success", "logged_out": True, "message": "Session token discarded."}
