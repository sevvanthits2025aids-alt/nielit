import { useState } from "react";
import { useAuth } from "../context/authContext";
import "./AuthStyles.css";

export function LoginPage({ onBackToPlatform, backendOnline, ollamaOnline }) {
  const { login, changePassword, user, isAuthenticated, authNotice, logout } = useAuth();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  // Password change state when backend flags must_change_password
  const [currentPw, setCurrentPw] = useState("");
  const [newPw, setNewPw] = useState("");
  const [confirmPw, setConfirmPw] = useState("");
  const [showNewPw, setShowNewPw] = useState(false);

  const mustChangePassword = Boolean(isAuthenticated && user?.must_change_password);

  const handleLogin = async (event) => {
    event.preventDefault();
    if (!username.trim() || !password) {
      setError("Enter both username and password.");
      return;
    }
    setError("");
    setSubmitting(true);
    try {
      await login(username, password);
      setPassword("");
    } catch (err) {
      setError(err.message || "Authentication failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleForcePasswordChange = async (event) => {
    event.preventDefault();
    if (!currentPw || !newPw || !confirmPw) {
      setError("Complete all password fields.");
      return;
    }
    if (newPw !== confirmPw) {
      setError("New password and confirmation do not match.");
      return;
    }
    setError("");
    setSubmitting(true);
    try {
      await changePassword(currentPw, newPw);
      setCurrentPw("");
      setNewPw("");
      setConfirmPw("");
    } catch (err) {
      setError(err.message || "Could not update password.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="auth-shell">
      <div className="auth-backdrop-grid" aria-hidden="true" />
      <header className="auth-topbar">
        <button type="button" className="auth-brand-btn" onClick={onBackToPlatform}>
          <span className="auth-brand-mark">IA</span>
          <span>
            <strong>INDUSTRIAL AI</strong>
            <small>SOVEREIGN WORKBENCH</small>
          </span>
        </button>
        <div className="auth-topbar-status">
          <span className={`auth-dot ${backendOnline ? "online" : "offline"}`} />
          <span>
            {backendOnline
              ? ollamaOnline
                ? "BACKEND AVAILABLE · AI SERVICE AVAILABLE"
                : "BACKEND AVAILABLE · AI SERVICE UNAVAILABLE"
              : "LOCAL API CHECKING / OFFLINE"}
          </span>
          {onBackToPlatform && (
            <button type="button" className="auth-link-btn" onClick={onBackToPlatform}>
              ← Platform Overview
            </button>
          )}
        </div>
      </header>

      <main className="auth-container">
        <section className="auth-briefing" aria-label="Security posture">
          <span className="auth-eyebrow">OFFLINE INDUSTRIAL ACCESS CONTROL</span>
          <h1>
            Sovereign Intelligence.
            <br />
            <span>Authenticated Operations.</span>
          </h1>
          <p>
            Access confidential plant SOPs, engineering drawings, and local RAG
            workflows inside an air-gapped on-premise environment. Every request
            is authorized and logged locally.
          </p>
          <div className="auth-posture-grid">
            <div className="auth-posture-item">
              <span>01 / IDENTITY</span>
              <strong>Argon2id + Signed JWT</strong>
              <small>Offline credential verification with automatic token revocation.</small>
            </div>
            <div className="auth-posture-item">
              <span>02 / ISOLATION</span>
              <strong>4-Role RBAC &amp; Document ACL</strong>
              <small>Private, department, and organization boundaries enforced on every query.</small>
            </div>
            <div className="auth-posture-item">
              <span>03 / AUDIT</span>
              <strong>Hash-Chained Event Log</strong>
              <small>Tamper-evident local activity trail with zero external transmission.</small>
            </div>
          </div>
        </section>

        <section className="auth-card" aria-label="Authentication form">
          {!mustChangePassword ? (
            <>
              <div className="auth-card-header">
                <span className="auth-eyebrow">WORKBENCH SIGN IN</span>
                <h2>Operator &amp; Engineering Access</h2>
                <p>Sign in with your organization&apos;s local credentials.</p>
              </div>

              {(authNotice || error) && (
                <div className="auth-alert" role="alert">
                  {error || authNotice}
                </div>
              )}

              <form className="auth-form" onSubmit={handleLogin} noValidate>
                <label className="auth-field">
                  <span>Username</span>
                  <input
                    type="text"
                    name="username"
                    autoComplete="username"
                    placeholder="e.g. admin or plant_engineer"
                    value={username}
                    onChange={(e) => setUsername(e.target.value)}
                    disabled={submitting}
                    required
                  />
                </label>

                <label className="auth-field">
                  <span>Password</span>
                  <div className="auth-password-wrap">
                    <input
                      type={showPassword ? "text" : "password"}
                      name="password"
                      autoComplete="current-password"
                      placeholder="Enter your password"
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      disabled={submitting}
                      required
                    />
                    <button
                      type="button"
                      className="auth-toggle-pw"
                      onClick={() => setShowPassword((prev) => !prev)}
                      aria-label={showPassword ? "Hide password" : "Show password"}
                    >
                      {showPassword ? "Hide" : "Show"}
                    </button>
                  </div>
                </label>

                <button type="submit" className="auth-submit-btn" disabled={submitting}>
                  {submitting ? (
                    <>
                      <span className="auth-spinner" aria-hidden="true" />
                      Verifying credentials...
                    </>
                  ) : (
                    "Sign in to Workspace →"
                  )}
                </button>
              </form>

              <footer className="auth-card-footer">
                <span>100% LOCAL · NO CLOUD AUTHENTICATION</span>
                <span>4-ROLE RBAC ENFORCED</span>
              </footer>
            </>
          ) : (
            <>
              <div className="auth-card-header">
                <span className="auth-eyebrow">REQUIRED SECURITY ACTION</span>
                <h2>Update Initial Password</h2>
                <p>
                  Signed in as <strong>{user?.username}</strong>. Set a new password
                  (minimum 10 characters with uppercase, lowercase, and digit) before entering.
                </p>
              </div>

              {error && (
                <div className="auth-alert" role="alert">
                  {error}
                </div>
              )}

              <form className="auth-form" onSubmit={handleForcePasswordChange} noValidate>
                <label className="auth-field">
                  <span>Current Password</span>
                  <input
                    type="password"
                    autoComplete="current-password"
                    value={currentPw}
                    onChange={(e) => setCurrentPw(e.target.value)}
                    disabled={submitting}
                    required
                  />
                </label>

                <label className="auth-field">
                  <span>New Password</span>
                  <div className="auth-password-wrap">
                    <input
                      type={showNewPw ? "text" : "password"}
                      autoComplete="new-password"
                      value={newPw}
                      onChange={(e) => setNewPw(e.target.value)}
                      disabled={submitting}
                      required
                    />
                    <button
                      type="button"
                      className="auth-toggle-pw"
                      onClick={() => setShowNewPw((prev) => !prev)}
                      aria-label={showNewPw ? "Hide new password" : "Show new password"}
                    >
                      {showNewPw ? "Hide" : "Show"}
                    </button>
                  </div>
                </label>

                <label className="auth-field">
                  <span>Confirm New Password</span>
                  <input
                    type={showNewPw ? "text" : "password"}
                    autoComplete="new-password"
                    value={confirmPw}
                    onChange={(e) => setConfirmPw(e.target.value)}
                    disabled={submitting}
                    required
                  />
                </label>

                <div className="auth-action-row">
                  <button type="submit" className="auth-submit-btn" disabled={submitting}>
                    {submitting ? "Updating password..." : "Update & Continue →"}
                  </button>
                  <button type="button" className="auth-secondary-btn" onClick={logout} disabled={submitting}>
                    Sign out
                  </button>
                </div>
              </form>
            </>
          )}
        </section>
      </main>
    </div>
  );
}
