import { useCallback, useEffect, useRef, useState } from "react";
import { API_BASE, AuthContext } from "./authContext";

const TOKEN_KEY = "industrial_ai_jwt";
const USER_KEY = "industrial_ai_user";
const EXPIRY_KEY = "industrial_ai_jwt_exp";

function readStoredAuth() {
  try {
    const token = sessionStorage.getItem(TOKEN_KEY) || "";
    const rawUser = sessionStorage.getItem(USER_KEY);
    const expiresAt = sessionStorage.getItem(EXPIRY_KEY) || "";
    const user = rawUser ? JSON.parse(rawUser) : null;
    if (!token || !user) return { token: "", user: null, expiresAt: "" };
    if (expiresAt && Date.parse(expiresAt) <= Date.now()) {
      sessionStorage.removeItem(TOKEN_KEY);
      sessionStorage.removeItem(USER_KEY);
      sessionStorage.removeItem(EXPIRY_KEY);
      return { token: "", user: null, expiresAt: "" };
    }
    return { token, user, expiresAt };
  } catch {
    return { token: "", user: null, expiresAt: "" };
  }
}

function writeStoredAuth(token, user, expiresAt) {
  try {
    if (token && user) {
      sessionStorage.setItem(TOKEN_KEY, token);
      sessionStorage.setItem(USER_KEY, JSON.stringify(user));
      if (expiresAt) {
        sessionStorage.setItem(EXPIRY_KEY, expiresAt);
      } else {
        sessionStorage.removeItem(EXPIRY_KEY);
      }
    } else {
      sessionStorage.removeItem(TOKEN_KEY);
      sessionStorage.removeItem(USER_KEY);
      sessionStorage.removeItem(EXPIRY_KEY);
    }
  } catch {
    // Ignore storage quota errors; in-memory state remains active.
  }
}

async function parseJsonSafe(response) {
  const text = await response.text();
  try {
    return text ? JSON.parse(text) : {};
  } catch {
    return { error: text || `HTTP ${response.status}` };
  }
}

export function AuthProvider({ children }) {
  const initial = readStoredAuth();
  const [token, setToken] = useState(initial.token);
  const [user, setUser] = useState(initial.user);
  const [expiresAt, setExpiresAt] = useState(initial.expiresAt);
  const [initializing, setInitializing] = useState(Boolean(initial.token));
  const [authNotice, setAuthNotice] = useState("");
  const tokenRef = useRef(initial.token);
  const expiresAtRef = useRef(initial.expiresAt);

  useEffect(() => {
    tokenRef.current = token;
  }, [token]);

  useEffect(() => {
    expiresAtRef.current = expiresAt;
  }, [expiresAt]);

  const clearAuthState = useCallback((notice = "") => {
    tokenRef.current = "";
    expiresAtRef.current = "";
    setToken("");
    setUser(null);
    setExpiresAt("");
    writeStoredAuth("", null, "");
    setAuthNotice(notice);
  }, []);

  const applyAuthSession = useCallback((newToken, newUser, newExpiresAt = "") => {
    tokenRef.current = newToken;
    expiresAtRef.current = newExpiresAt;
    setToken(newToken);
    setUser(newUser);
    setExpiresAt(newExpiresAt);
    writeStoredAuth(newToken, newUser, newExpiresAt);
    setAuthNotice("");
  }, []);

  const authFetch = useCallback(
    async (pathOrUrl, options = {}) => {
      const url = pathOrUrl.startsWith("http") ? pathOrUrl : `${API_BASE}${pathOrUrl}`;
      const headers = new Headers(options.headers || {});
      const activeToken = tokenRef.current;
      if (activeToken && !headers.has("Authorization")) {
        headers.set("Authorization", `Bearer ${activeToken}`);
      }
      const response = await fetch(url, { ...options, headers });
      if (response.status === 401 && activeToken && !url.endsWith("/auth/login")) {
        clearAuthState("Your session expired or was revoked. Please sign in again.");
      }
      return response;
    },
    [clearAuthState]
  );

  // Verify persisted session token once on mount (browser reload / reopen)
  useEffect(() => {
    let active = true;
    const verifySession = async () => {
      if (!tokenRef.current) {
        if (active) setInitializing(false);
        return;
      }
      try {
        const res = await fetch(`${API_BASE}/auth/me`, {
          headers: { Authorization: `Bearer ${tokenRef.current}` },
        });
        if (!active) return;
        if (!res.ok) {
          clearAuthState("Your previous session expired or is no longer valid. Please sign in again.");
        } else {
          const data = await res.json();
          if (data?.user) {
            setUser(data.user);
            writeStoredAuth(tokenRef.current, data.user, expiresAtRef.current);
          }
        }
      } catch (err) {
        console.error("Session restoration check could not reach backend:", err);
      } finally {
        if (active) setInitializing(false);
      }
    };
    verifySession();
    return () => {
      active = false;
    };
  }, [clearAuthState]);

  // Enforce automatic client-side expiry when expiresAt is reached
  useEffect(() => {
    if (!token || !expiresAt) return undefined;
    const msRemaining = Date.parse(expiresAt) - Date.now();
    if (Number.isNaN(msRemaining)) return undefined;
    const delay = Math.max(0, Math.min(msRemaining, 2147483647));
    const timer = window.setTimeout(() => {
      clearAuthState("Your session has expired. Please sign in again.");
    }, delay);
    return () => window.clearTimeout(timer);
  }, [token, expiresAt, clearAuthState]);

  const login = useCallback(
    async (username, password) => {
      let res;
      try {
        res = await fetch(`${API_BASE}/auth/login`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username: username.trim(), password }),
        });
      } catch (err) {
        console.error("Login request failed:", err);
        throw new Error(
          `Cannot reach local backend API at ${API_BASE}. Ensure the backend server is running on http://127.0.0.1:5055.`
        );
      }
      const data = await parseJsonSafe(res);
      if (!res.ok) {
        throw new Error(data.error || `Authentication failed (HTTP ${res.status})`);
      }
      applyAuthSession(data.token, data.user, data.expires_at || "");
      return data.user;
    },
    [applyAuthSession]
  );

  const logout = useCallback(async () => {
    const activeToken = tokenRef.current;
    try {
      if (activeToken) {
        await fetch(`${API_BASE}/auth/logout`, {
          method: "POST",
          headers: { Authorization: `Bearer ${activeToken}` },
        });
      }
    } catch {
      // Clear local session regardless of network failure
    } finally {
      clearAuthState("");
    }
  }, [clearAuthState]);

  const changePassword = useCallback(
    async (currentPassword, newPassword) => {
      const res = await authFetch("/auth/change-password", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          current_password: currentPassword,
          new_password: newPassword,
        }),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok) {
        throw new Error(data.error || `Password update failed (HTTP ${res.status})`);
      }
      if (data.token && data.user) {
        applyAuthSession(data.token, data.user, data.expires_at || "");
      }
      return data;
    },
    [authFetch, applyAuthSession]
  );

  const refreshUser = useCallback(async () => {
    if (!tokenRef.current) return null;
    const res = await authFetch("/auth/me");
    if (!res.ok) return null;
    const data = await parseJsonSafe(res);
    if (data?.user) {
      setUser(data.user);
      writeStoredAuth(tokenRef.current, data.user, expiresAt);
      return data.user;
    }
    return null;
  }, [authFetch, expiresAt]);

  const hasPermission = useCallback(
    (perm) => Boolean(user?.permissions?.includes(perm)),
    [user]
  );

  const hasRole = useCallback(
    (...roles) => Boolean(user?.role && roles.includes(user.role)),
    [user]
  );

  return (
    <AuthContext.Provider
      value={{
        apiBase: API_BASE,
        token,
        user,
        expiresAt,
        initializing,
        authNotice,
        setAuthNotice,
        isAuthenticated: Boolean(token && user),
        login,
        logout,
        changePassword,
        refreshUser,
        authFetch,
        hasPermission,
        hasRole,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}
