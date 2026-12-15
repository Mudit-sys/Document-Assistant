import React, { useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { API_BASE } from "../config";

const LoginPage = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();
  const [notice, setNotice] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const isSignUp = searchParams.get("mode") === "signup";

  const setMode = (mode) => {
    setNotice("");
    setSearchParams({ mode });
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setNotice("");
    setIsSubmitting(true);
    const formData = new FormData(event.currentTarget);
    const password = formData.get("password");
    if (isSignUp && password !== formData.get("confirm_password")) {
      setNotice("Passwords do not match.");
      setIsSubmitting(false);
      return;
    }
    try {
      const response = await fetch(
        `${API_BASE}/api/auth/${isSignUp ? "signup" : "login"}`,
        {
          method: "POST",
          credentials: "include",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            username: formData.get("username"),
            password,
            ...(isSignUp && {
              confirm_password: formData.get("confirm_password"),
            }),
          }),
        },
      );
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Unable to access your account.");
      }
      navigate("/");
    } catch (error) {
      setNotice(error.message || "Could not connect to the account service.");
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <main className="auth-page">
      <section className="auth-panel">
        <div className="auth-form-wrap">
          <Link className="auth-brand" to="/">
            <span className="auth-brand-mark">R</span>
            <span>Paper Assistant</span>
          </Link>
          <Link className="auth-back-link" to="/">
            <span aria-hidden="true">←</span> Continue as guest
          </Link>
          <p className="auth-eyebrow">Welcome to Paper Assistant</p>
          <h2>{isSignUp ? "Create your account" : "Welcome back"}</h2>
          <p className="auth-description">
            {isSignUp
              ? "Set up an account to keep your research close."
              : "Log in to return to your research workspace."}
          </p>

          <div
            className="auth-mode-switch"
            role="tablist"
            aria-label="Account action"
          >
            <button
              type="button"
              role="tab"
              aria-selected={!isSignUp}
              className={!isSignUp ? "active" : ""}
              onClick={() => setMode("login")}
            >
              Log in
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={isSignUp}
              className={isSignUp ? "active" : ""}
              onClick={() => setMode("signup")}
            >
              Sign up
            </button>
          </div>

          <form className="auth-form" onSubmit={handleSubmit}>
            <label>
              Username
              <input
                autoComplete="username"
                name="username"
                minLength={3}
                maxLength={32}
                pattern="[-A-Za-z0-9_.]+"
                placeholder="Your username"
                required
              />
            </label>
            <label>
              Password
              <input
                autoComplete={isSignUp ? "new-password" : "current-password"}
                name="password"
                type="password"
                minLength={12}
                maxLength={128}
                placeholder="At least 12 characters"
                required
              />
            </label>
            {isSignUp && (
              <label>
                Re-enter password
                <input
                  autoComplete="new-password"
                  name="confirm_password"
                  type="password"
                  minLength={12}
                  maxLength={128}
                  placeholder="Re-enter your password"
                  required
                />
              </label>
            )}
            <button
              className="auth-submit"
              type="submit"
              disabled={isSubmitting}
            >
              {isSubmitting
                ? "Please wait..."
                : isSignUp
                  ? "Create account"
                  : "Log in"}
            </button>
            {notice && (
              <p className="auth-notice" role="status">
                {notice}
              </p>
            )}
          </form>

          <p className="auth-terms">
            By continuing, you agree to use this workspace responsibly.
          </p>
        </div>
      </section>
    </main>
  );
};

export default LoginPage;
