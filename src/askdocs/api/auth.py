"""Authentication endpoints: register, login, current user."""

from fastapi import APIRouter, HTTPException, Request, status

from askdocs.api.deps import CurrentUserDep, SessionDep
from askdocs.api.schemas import LoginRequest, RegisterRequest, TokenResponse, UserResponse
from askdocs.audit import audit_event
from askdocs.repositories.identity import UserRepository
from askdocs.security import create_access_token, hash_password, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])

_INVALID_CREDENTIALS = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Invalid email or password",
    headers={"WWW-Authenticate": "Bearer"},
)


@router.post("/register", status_code=status.HTTP_201_CREATED, response_model=UserResponse)
def register(body: RegisterRequest, session: SessionDep) -> UserResponse:
    users = UserRepository(session)
    if users.get_by_email(body.email) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Email already registered"
        )
    user = users.create(
        email=body.email,
        display_name=body.display_name,
        password_hash=hash_password(body.password),
    )
    audit_event("auth.register", actor_id=str(user.id), email=body.email)
    return UserResponse.model_validate(user)


@router.post("/login", response_model=TokenResponse)
def login(body: LoginRequest, request: Request, session: SessionDep) -> TokenResponse:
    user = UserRepository(session).get_by_email(body.email)
    # One generic error for unknown email, wrong password, and deactivated
    # accounts alike — the response must not reveal which part failed.
    if user is None or not user.is_active or not verify_password(body.password, user.password_hash):
        # The audit trail records the attempted email (that is the point of a
        # login audit) but never the password — and the response stays a
        # single generic 401 either way.
        audit_event(
            "auth.login",
            outcome="failure",
            reason="invalid_credentials",
            email=body.email,
        )
        raise _INVALID_CREDENTIALS
    settings = request.app.state.settings
    token = create_access_token(
        user_id=user.id,
        secret_key=settings.secret_key,
        algorithm=settings.jwt_algorithm,
        ttl_minutes=settings.access_token_ttl_minutes,
    )
    audit_event("auth.login", actor_id=str(user.id), email=body.email)
    return TokenResponse(
        access_token=token, expires_in=settings.access_token_ttl_minutes * 60
    )


@router.get("/me", response_model=UserResponse)
def read_current_user(current_user: CurrentUserDep) -> UserResponse:
    return UserResponse.model_validate(current_user)
