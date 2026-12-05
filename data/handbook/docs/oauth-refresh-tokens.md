# Access tokens, refresh tokens and JWTs

OAuth 2.0 separates short-lived access tokens, presented to APIs on every request, from long-lived refresh tokens used only to obtain new access tokens.

## JWT access tokens

A JSON Web Token has a header, a payload of claims (issuer, subject, audience, expiry `exp`) and a signature. APIs validate it locally by checking the signature, typically RS256 or EdDSA with keys fetched from the issuer's JWKS endpoint, plus the expiry and audience. Because validation needs no database lookup, a JWT cannot easily be revoked before it expires, so access tokens should live minutes, not days. Never accept the `none` algorithm.

## Refresh token rotation

Each time a refresh token is used, the server issues a new one and invalidates the old one. If an old refresh token is ever presented again, the token was stolen or leaked, so the server revokes the entire token family and forces the user to sign in again. This is called reuse detection.

## Storage

In browsers, refresh tokens belong in HttpOnly, Secure, SameSite cookies, which page scripts cannot read, rather than in localStorage where any cross-site scripting bug can steal them. Public clients such as single-page and mobile apps must use the authorization code flow with PKCE.
