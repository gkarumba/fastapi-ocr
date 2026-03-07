"""
Security module for authentication and authorization.
Handles JWT token creation/validation and password hashing.
"""

from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Union

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from passlib.context import CryptContext

from app.config import settings

# Password hashing configuration
# bcrypt is the industry standard - slow by design to resist brute force
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# HTTP Bearer token scheme for FastAPI
# This tells FastAPI to expect "Authorization: Bearer <token>" headers
security_scheme = HTTPBearer(auto_error=False)


class User:
    """
    Simple user model for request context.
    In production, this would be a full SQLAlchemy model with roles, permissions, etc.
    """

    def __init__(self, user_id: str, email: str, is_active: bool = True):
        self.id = user_id
        self.email = email
        self.is_active = is_active

    def __repr__(self) -> str:
        return f"User(id={self.id}, email={self.email})"


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verify a plain password against a hashed password.

    Args:
        plain_password: The password the user typed
        hashed_password: The password stored in database (bcrypt hash)

    Returns:
        True if passwords match, False otherwise

    Example:
        >>> hash = get_password_hash("secret123")
        >>> verify_password("secret123", hash)
        True
        >>> verify_password("wrong", hash)
        False
    """
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    """
    Hash a password for storing in database.

    Args:
        password: Plain text password

    Returns:
        bcrypt hashed password (includes salt automatically)

    Note:
        bcrypt automatically generates a random salt for each hash,
        making rainbow table attacks impossible.
    """
    return pwd_context.hash(password)


def create_access_token(
    subject: Union[str, Any],
    expires_delta: Optional[timedelta] = None,
    extra_claims: Optional[dict] = None,
) -> str:
    """
    Create a JWT (JSON Web Token) for authentication.

    JWT Structure: header.payload.signature
    - Header: Algorithm and token type
    - Payload: Data (user_id, expiration, etc.)
    - Signature: Ensures token wasn't tampered with

    Args:
        subject: Usually the user_id (who this token belongs to)
        expires_delta: How long until token expires (default: 30 minutes)
        extra_claims: Additional data to embed in token

    Returns:
        Encoded JWT string

    Example decoded payload:
        {
            "sub": "user_123",
            "exp": 1704067200,
            "iat": 1704065400,
            "type": "access"
        }
    """
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(
            minutes=settings.access_token_expire_minutes
        )

    # JWT payload (claims)
    to_encode = {
        "sub": str(subject),  # Subject (user identifier)
        "exp": expire,  # Expiration timestamp
        "iat": datetime.now(timezone.utc),  # Issued at
        "type": "access",  # Token type (access vs refresh)
    }

    # Add any extra claims (permissions, roles, etc.)
    if extra_claims:
        to_encode.update(extra_claims)

    # Encode with secret key and algorithm
    encoded_jwt = jwt.encode(
        to_encode, settings.secret_key, algorithm=settings.algorithm
    )
    return encoded_jwt


def decode_token(token: str) -> Optional[dict]:
    """
    Decode and validate a JWT token.

    Args:
        token: The JWT string from Authorization header

    Returns:
        Decoded payload dictionary if valid, None if invalid

    Raises:
        JWTError: If token is malformed or signature invalid
    """
    try:
        payload = jwt.decode(
            token, settings.secret_key, algorithms=[settings.algorithm]
        )
        return payload
    except JWTError:
        # Token expired, invalid signature, or malformed
        return None


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security_scheme),
) -> User:
    """
    FastAPI dependency to extract and validate current user from JWT.

    Use this in route definitions:
        @app.get("/protected")
        async def protected_route(user: User = Depends(get_current_user)):
            return {"message": f"Hello {user.email}"}

    Args:
        credentials: Bearer token from HTTP header (injected by FastAPI)

    Returns:
        User object if token is valid

    Raises:
        HTTPException: 401 if no token, 403 if token invalid/expired
    """
    # Case 1: No token provided
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = credentials.credentials

    # Case 2: Token provided but invalid
    payload = decode_token(token)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Extract user info from token
    user_id: str = payload.get("sub")
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Token missing subject claim",
        )

    # In production: Query database to verify user still exists and is active
    # For demo: Create user object from token data
    user = User(
        user_id=user_id,
        email=payload.get("email", f"user_{user_id}@example.com"),
        is_active=payload.get("is_active", True),
    )

    # Case 3: User inactive
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is deactivated",
        )

    return user


async def get_current_active_user(
    current_user: User = Depends(get_current_user),
) -> User:
    """
    Additional dependency to ensure user is active.
    Combines with get_current_user for extra validation.
    """
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Inactive user"
        )
    return current_user


def create_refresh_token(subject: Union[str, Any]) -> str:
    """
    Create a long-lived refresh token for getting new access tokens.

    Refresh tokens are used when access tokens expire (e.g., after 30 min).
    Instead of making user log in again, use refresh token to get new access token.

    Args:
        subject: User identifier

    Returns:
        JWT refresh token (expires in 7 days by default)
    """
    expire = datetime.now(timezone.utc) + timedelta(days=7)
    to_encode = {
        "sub": str(subject),
        "exp": expire,
        "iat": datetime.now(timezone.utc),
        "type": "refresh",  # Different from access token
    }
    return jwt.encode(to_encode, settings.secret_key, algorithm=settings.algorithm)
