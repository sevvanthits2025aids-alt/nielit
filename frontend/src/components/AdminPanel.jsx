import { useCallback, useEffect, useState } from "react";
import { useAuth } from "../context/authContext";
import { formatTimestampIST } from "../utils/dateTime";
import "./AuthStyles.css";

const ROLES = ["admin", "engineer", "operator", "auditor"];
const VISIBILITIES = ["private", "department", "organization"];

async function readJson(res) {
  const txt = await res.text();
  try {
    return txt ? JSON.parse(txt) : {};
  } catch {
    return { error: txt || `HTTP ${res.status}` };
  }
}

export function DocumentAccessPanel({
  documents,
  selectedSource,
  onSelectSource,
  onRefreshDocuments,
}) {
  const { authFetch, user, hasRole } = useAuth();
  const [busyId, setBusyId] = useState(null);
  const [feedback, setFeedback] = useState("");
  const [error, setError] = useState("");

  const canManageDoc = (doc) => {
    if (!user || !doc) return false;
    if (!hasRole("admin", "engineer")) return false;
    if (doc.visibility === "private") {
      return Number(doc.owner_id) === Number(user.id);
    }
    return Number(doc.owner_id) === Number(user.id) || user.role === "admin";
  };

  const handleVisibilityChange = async (doc, newVisibility) => {
    setBusyId(doc.id);
    setError("");
    setFeedback("");
    try {
      const res = await authFetch(`/auth/documents/${doc.id}/visibility`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          visibility: newVisibility,
          department: doc.department || user?.department || "",
        }),
      });
      const data = await readJson(res);
      if (!res.ok) {
        throw new Error(data.error || "Could not update document visibility.");
      }
      setFeedback(`Updated '${doc.display_name}' visibility to ${newVisibility}.`);
      await onRefreshDocuments();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <section className="rbac-panel">
      <div className="panel-header">
        <div>
          <span className="section-label">DOCUMENT ACCESS CONTROL</span>
          <h3>Authorized Industrial Records</h3>
        </div>
        <button type="button" className="text-btn" onClick={onRefreshDocuments}>
          Refresh list
        </button>
      </div>
      <p className="tool-description">
        Only records permitted by your role, department, and ownership ACL are shown.
        Select a document below as your active RAG context.
      </p>

      {feedback && <div className="rbac-banner success">{feedback}</div>}
      {error && <div className="rbac-banner error">{error}</div>}

      {documents.length === 0 ? (
        <p className="empty-note">No authorized documents are currently available to your account.</p>
      ) : (
        <div className="rbac-table-wrap">
          <table className="rbac-table">
            <thead>
              <tr>
                <th>Document</th>
                <th>Type</th>
                <th>Owner</th>
                <th>Visibility</th>
                <th>Department</th>
                <th>Active Context</th>
              </tr>
            </thead>
            <tbody>
              {documents.map((doc) => {
                const isSelected = selectedSource === doc.storage_name;
                const editable = canManageDoc(doc);
                return (
                  <tr key={doc.id} className={isSelected ? "selected-row" : ""}>
                    <td>
                      <strong>{doc.display_name}</strong>
                      {doc.is_legacy ? <span className="rbac-tag muted">LEGACY</span> : null}
                    </td>
                    <td>{doc.doc_type}</td>
                    <td>{doc.owner_username || `User #${doc.owner_id}`}</td>
                    <td>
                      {editable ? (
                        <select
                          aria-label={`Visibility for ${doc.display_name}`}
                          className="rbac-select"
                          value={doc.visibility}
                          disabled={busyId === doc.id}
                          onChange={(e) => handleVisibilityChange(doc, e.target.value)}
                        >
                          {VISIBILITIES.map((v) => (
                            <option key={v} value={v}>
                              {v}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <span className={`rbac-pill vis-${doc.visibility}`}>{doc.visibility}</span>
                      )}
                    </td>
                    <td>{doc.department || "—"}</td>
                    <td>
                      <button
                        type="button"
                        className={isSelected ? "rbac-btn active" : "rbac-btn"}
                        onClick={() => onSelectSource(doc.storage_name, doc.display_name)}
                      >
                        {isSelected ? "Active ✓" : "Select"}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function UserManagementPanel() {
  const { authFetch, user: currentUser } = useAuth();
  const [users, setUsers] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState("");

  const [newUsername, setNewUsername] = useState("");
  const [newFullName, setNewFullName] = useState("");
  const [newDepartment, setNewDepartment] = useState("");
  const [newRole, setNewRole] = useState("operator");
  const [newPassword, setNewPassword] = useState("");
  const [mustChange, setMustChange] = useState(true);
  const [creating, setCreating] = useState(false);

  const loadUsers = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await authFetch("/auth/users");
      const data = await readJson(res);
      if (!res.ok) throw new Error(data.error || "Unable to load users.");
      setUsers(Array.isArray(data.users) ? data.users : []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [authFetch]);

  useEffect(() => {
    let active = true;
    authFetch("/auth/users")
      .then(async (res) => {
        const data = await readJson(res);
        if (!active) return;
        if (!res.ok) throw new Error(data.error || "Unable to load users.");
        setUsers(Array.isArray(data.users) ? data.users : []);
        setError("");
      })
      .catch((err) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [authFetch]);

  const handleCreateUser = async (event) => {
    event.preventDefault();
    setError("");
    setFeedback("");
    setCreating(true);
    try {
      const res = await authFetch("/auth/users", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: newUsername.trim(),
          full_name: newFullName.trim(),
          department: newDepartment.trim(),
          role: newRole,
          password: newPassword,
          must_change_password: mustChange,
        }),
      });
      const data = await readJson(res);
      if (!res.ok) throw new Error(data.error || "User creation failed.");
      setFeedback(`Created user '${data.user.username}' (${data.user.role}).`);
      setNewUsername("");
      setNewFullName("");
      setNewDepartment("");
      setNewPassword("");
      await loadUsers();
    } catch (err) {
      setError(err.message);
    } finally {
      setCreating(false);
    }
  };

  const handlePatchUser = async (targetUser, patch) => {
    setError("");
    setFeedback("");
    try {
      const res = await authFetch(`/auth/users/${targetUser.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      const data = await readJson(res);
      if (!res.ok) throw new Error(data.error || "User update failed.");
      setFeedback(`Updated '${targetUser.username}'.`);
      await loadUsers();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <section className="rbac-panel">
      <div className="panel-header">
        <div>
          <span className="section-label">IDENTITY PROVISIONING</span>
          <h3>User &amp; Role Administration</h3>
        </div>
        <button type="button" className="text-btn" onClick={loadUsers}>
          Refresh
        </button>
      </div>
      <p className="tool-description">
        Provision local on-premise user accounts, assign RBAC roles, and deactivate accounts.
        Role or status changes immediately revoke active sessions.
      </p>

      {feedback && <div className="rbac-banner success">{feedback}</div>}
      {error && <div className="rbac-banner error">{error}</div>}

      <form className="rbac-create-form" onSubmit={handleCreateUser}>
        <input
          type="text"
          placeholder="Username (3-64 chars)"
          value={newUsername}
          onChange={(e) => setNewUsername(e.target.value)}
          required
        />
        <input
          type="text"
          placeholder="Full name"
          value={newFullName}
          onChange={(e) => setNewFullName(e.target.value)}
        />
        <input
          type="text"
          placeholder="Department (e.g. Mechanical)"
          value={newDepartment}
          onChange={(e) => setNewDepartment(e.target.value)}
        />
        <select value={newRole} onChange={(e) => setNewRole(e.target.value)} aria-label="Role">
          {ROLES.map((r) => (
            <option key={r} value={r}>
              {r}
            </option>
          ))}
        </select>
        <input
          type="password"
          placeholder="Password (10+ chars, Aa1)"
          value={newPassword}
          onChange={(e) => setNewPassword(e.target.value)}
          required
        />
        <label className="rbac-checkbox">
          <input
            type="checkbox"
            checked={mustChange}
            onChange={(e) => setMustChange(e.target.checked)}
          />
          Require password change
        </label>
        <button type="submit" className="primary-btn rbac-submit" disabled={creating}>
          {creating ? "Creating..." : "Create User"}
        </button>
      </form>

      {loading ? (
        <p className="empty-note">Loading local user directory...</p>
      ) : (
        <div className="rbac-table-wrap">
          <table className="rbac-table">
            <thead>
              <tr>
                <th>Username</th>
                <th>Full Name</th>
                <th>Department</th>
                <th>Role</th>
                <th>Status</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {users.map((u) => {
                const isSelf = Number(currentUser?.id) === Number(u.id);
                return (
                  <tr key={u.id}>
                    <td>
                      <strong>{u.username}</strong>
                      {isSelf && <span className="rbac-tag">YOU</span>}
                    </td>
                    <td>{u.full_name || "—"}</td>
                    <td>{u.department || "—"}</td>
                    <td>
                      <select
                        aria-label={`Role for ${u.username}`}
                        className="rbac-select"
                        value={u.role}
                        disabled={isSelf}
                        onChange={(e) => handlePatchUser(u, { role: e.target.value })}
                      >
                        {ROLES.map((r) => (
                          <option key={r} value={r}>
                            {r}
                          </option>
                        ))}
                      </select>
                    </td>
                    <td>
                      <span className={`rbac-pill ${u.is_active ? "vis-organization" : "vis-private"}`}>
                        {u.is_active ? "Active" : "Disabled"}
                      </span>
                    </td>
                    <td>
                      <button
                        type="button"
                        className="rbac-btn"
                        disabled={isSelf}
                        onClick={() => handlePatchUser(u, { is_active: !u.is_active })}
                      >
                        {u.is_active ? "Disable" : "Enable"}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function AuditLogsPanel() {
  const { authFetch } = useAuth();
  const [logs, setLogs] = useState([]);
  const [total, setTotal] = useState(0);
  const [integrity, setIntegrity] = useState(null);
  const [actionFilter, setActionFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadAudit = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const params = new URLSearchParams({ limit: "80", offset: "0", verify: "true" });
      if (actionFilter.trim()) params.set("action", actionFilter.trim());
      const res = await authFetch(`/auth/audit-logs?${params.toString()}`);
      const data = await readJson(res);
      if (!res.ok) throw new Error(data.error || "Failed to load audit logs.");
      setLogs(Array.isArray(data.logs) ? data.logs : []);
      setTotal(data.total || 0);
      setIntegrity(data.chain_integrity || null);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [authFetch, actionFilter]);

  useEffect(() => {
    let active = true;
    const params = new URLSearchParams({ limit: "80", offset: "0", verify: "true" });
    if (actionFilter.trim()) params.set("action", actionFilter.trim());
    authFetch(`/auth/audit-logs?${params.toString()}`)
      .then(async (res) => {
        const data = await readJson(res);
        if (!active) return;
        if (!res.ok) throw new Error(data.error || "Failed to load audit logs.");
        setLogs(Array.isArray(data.logs) ? data.logs : []);
        setTotal(data.total || 0);
        setIntegrity(data.chain_integrity || null);
        setError("");
      })
      .catch((err) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [authFetch, actionFilter]);

  return (
    <section className="rbac-panel">
      <div className="panel-header">
        <div>
          <span className="section-label">SECURITY COMPLIANCE</span>
          <h3>Hash-Chained Audit Trail</h3>
        </div>
        <div className="rbac-audit-controls">
          {integrity && (
            <span className={`rbac-pill ${integrity.valid ? "vis-organization" : "vis-private"}`}>
              CHAIN {integrity.valid ? `VERIFIED (${integrity.verified_entries})` : "BROKEN"}
            </span>
          )}
          <button type="button" className="text-btn" onClick={loadAudit}>
            Verify &amp; Refresh
          </button>
        </div>
      </div>

      <div className="rbac-filter-row">
        <input
          type="text"
          className="chunk-search"
          placeholder="Filter by action (e.g. LOGIN, UPLOAD_PDF, ASK, ACCESS_DENIED)"
          value={actionFilter}
          onChange={(e) => setActionFilter(e.target.value)}
        />
        <span className="rbac-count">{total} events</span>
      </div>

      {error && <div className="rbac-banner error">{error}</div>}

      {loading ? (
        <p className="empty-note">Verifying hash chain and loading audit records...</p>
      ) : logs.length === 0 ? (
        <p className="empty-note">No audit events match the current filter.</p>
      ) : (
        <div className="rbac-table-wrap">
          <table className="rbac-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Timestamp (IST)</th>
                <th>Actor</th>
                <th>Role</th>
                <th>Action</th>
                <th>Resource</th>
                <th>Status</th>
                <th>Details</th>
              </tr>
            </thead>
            <tbody>
              {logs.map((entry) => (
                <tr key={entry.id}>
                  <td>{entry.id}</td>
                  <td>{formatTimestampIST(entry.timestamp)}</td>
                  <td>{entry.username}</td>
                  <td>{entry.role}</td>
                  <td>
                    <span className="rbac-tag">{entry.action}</span>
                  </td>
                  <td className="rbac-mono">{entry.resource || "—"}</td>
                  <td>{entry.status_code}</td>
                  <td className="rbac-mono">{entry.details || "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

const SESSION_WINDOW_MS = 60 * 60 * 1000;

export function EmployeeActivityPanel() {
  const { authFetch } = useAuth();
  const [users, setUsers] = useState([]);
  const [auditLogs, setAuditLogs] = useState([]);
  const [snapshotMs, setSnapshotMs] = useState(() => Date.now());
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const refreshActivity = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [uRes, aRes] = await Promise.all([
        authFetch("/auth/users"),
        authFetch("/auth/audit-logs?limit=500&offset=0"),
      ]);
      const [uData, aData] = await Promise.all([readJson(uRes), readJson(aRes)]);
      if (!uRes.ok) throw new Error(uData.error || "Unable to load users.");
      if (!aRes.ok) throw new Error(aData.error || "Unable to load audit activity.");
      setUsers(Array.isArray(uData.users) ? uData.users : []);
      setAuditLogs(Array.isArray(aData.logs) ? aData.logs : []);
      setSnapshotMs(Date.now());
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [authFetch]);

  useEffect(() => {
    let active = true;
    Promise.all([
      authFetch("/auth/users"),
      authFetch("/auth/audit-logs?limit=500&offset=0"),
    ])
      .then(async ([uRes, aRes]) => {
        const [uData, aData] = await Promise.all([readJson(uRes), readJson(aRes)]);
        if (!active) return;
        if (!uRes.ok) throw new Error(uData.error || "Unable to load users.");
        if (!aRes.ok) throw new Error(aData.error || "Unable to load audit activity.");
        setUsers(Array.isArray(uData.users) ? uData.users : []);
        setAuditLogs(Array.isArray(aData.logs) ? aData.logs : []);
        setSnapshotMs(Date.now());
        setError("");
      })
      .catch((err) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [authFetch]);

  const employeeRows = users.map((u) => {
    const unameLower = String(u.username || "").toLowerCase();
    const userEvents = auditLogs.filter(
      (ev) => String(ev.username || "").toLowerCase() === unameLower
    );
    const latestLogin = userEvents.find((ev) => ev.action === "LOGIN") || null;
    const latestLogout = userEvents.find((ev) => ev.action === "LOGOUT") || null;
    const latestActivity =
      userEvents.find(
        (ev) => ev.action !== "LOGIN_FAILED" && ev.action !== "AUTH_REJECTED"
      ) || null;
    const loginSuccessCount = userEvents.filter((ev) => ev.action === "LOGIN").length;
    const loginFailedCount = userEvents.filter((ev) => ev.action === "LOGIN_FAILED").length;

    const loginIso = u.last_login_at || latestLogin?.timestamp || "";
    const loginMs = loginIso ? Date.parse(loginIso) : NaN;
    const logoutMs = latestLogout?.timestamp ? Date.parse(latestLogout.timestamp) : NaN;
    const activityMs = latestActivity?.timestamp ? Date.parse(latestActivity.timestamp) : loginMs;

    let statusLabel = "OFFLINE";
    let statusClass = "vis-private";
    let statusReason = "No sign-in recorded";

    if (!u.is_active) {
      statusLabel = "DISABLED";
      statusClass = "vis-private";
      statusReason = "Account disabled";
    } else if (!Number.isNaN(logoutMs) && (Number.isNaN(loginMs) || logoutMs >= loginMs)) {
      statusLabel = "OFFLINE";
      statusClass = "vis-private";
      statusReason = "Signed out";
    } else if (!Number.isNaN(loginMs) && snapshotMs - loginMs <= SESSION_WINDOW_MS) {
      statusLabel = "ACTIVE SESSION";
      statusClass = "vis-organization";
      statusReason = "Signed in (no heartbeat)";
    } else if (!Number.isNaN(loginMs)) {
      statusLabel = "OFFLINE";
      statusClass = "vis-department";
      statusReason = "Session window elapsed";
    }

    return {
      ...u,
      statusLabel,
      statusClass,
      statusReason,
      lastLoginAt: loginIso,
      lastSeenAt: Number.isNaN(activityMs) ? "" : latestActivity?.timestamp || loginIso,
      lastLogoutAt: latestLogout?.timestamp || "",
      loginSuccessCount,
      loginFailedCount,
    };
  });

  const authHistory = auditLogs
    .filter((ev) => ev.action === "LOGIN" || ev.action === "LOGIN_FAILED" || ev.action === "LOGOUT")
    .slice(0, 40);

  const activeCount = employeeRows.filter((r) => r.statusLabel === "ACTIVE SESSION").length;
  const offlineCount = employeeRows.length - activeCount;

  return (
    <section className="rbac-panel">
      <div className="panel-header">
        <div>
          <span className="section-label">OPERATIONAL OVERSIGHT</span>
          <h3>Employee Activity Monitor</h3>
        </div>
        <div className="rbac-audit-controls">
          <span className="rbac-pill vis-organization">{activeCount} ACTIVE SESSION</span>
          <span className="rbac-pill vis-private">{offlineCount} OFFLINE / DISABLED</span>
          <button type="button" className="text-btn" onClick={refreshActivity}>
            Refresh
          </button>
        </div>
      </div>

      <div className="readonly-notice" style={{ marginTop: "14px" }}>
        <strong>Data Source &amp; Heartbeat Status:</strong> Derived strictly from{" "}
        <code>GET /auth/users</code> and local hash-chained <code>GET /auth/audit-logs</code>.
        Live client heartbeat (<code>POST /auth/heartbeat</code> / <code>last_seen_at</code>) is
        not enabled on the backend; active sessions are inferred from recent sign-ins without a
        subsequent sign-out.
      </div>

      {error && <div className="rbac-banner error">{error}</div>}

      {loading ? (
        <p className="empty-note">Loading employee directory and audit activity...</p>
      ) : (
        <>
          <div className="rbac-table-wrap">
            <table className="rbac-table">
              <thead>
                <tr>
                  <th>Employee</th>
                  <th>Full Name</th>
                  <th>Role</th>
                  <th>Department</th>
                  <th>Status</th>
                  <th>Last Login (IST)</th>
                  <th>Last Seen (IST)</th>
                  <th>Last Logout (IST)</th>
                  <th>Logins (OK / Fail)</th>
                </tr>
              </thead>
              <tbody>
                {employeeRows.map((emp) => (
                  <tr key={emp.id}>
                    <td>
                      <strong>{emp.username}</strong>
                    </td>
                    <td>{emp.full_name || "—"}</td>
                    <td>
                      <span className="rbac-tag">{emp.role}</span>
                    </td>
                    <td>{emp.department || "—"}</td>
                    <td>
                      <span className={`rbac-pill ${emp.statusClass}`} title={emp.statusReason}>
                        {emp.statusLabel}
                      </span>
                      <div style={{ fontSize: "11px", color: "#8b9ba6", marginTop: "3px" }}>
                        {emp.statusReason}
                      </div>
                    </td>
                    <td className="rbac-mono">{formatTimestampIST(emp.lastLoginAt)}</td>
                    <td className="rbac-mono">{formatTimestampIST(emp.lastSeenAt)}</td>
                    <td className="rbac-mono">{formatTimestampIST(emp.lastLogoutAt)}</td>
                    <td>
                      {emp.loginSuccessCount} / {emp.loginFailedCount}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div style={{ marginTop: "24px" }}>
            <span className="section-label">RECENT LOGIN &amp; LOGOUT HISTORY</span>
            {authHistory.length === 0 ? (
              <p className="empty-note">No login or logout events recorded yet.</p>
            ) : (
              <div className="rbac-table-wrap">
                <table className="rbac-table">
                  <thead>
                    <tr>
                      <th>Timestamp (IST)</th>
                      <th>Username</th>
                      <th>Role</th>
                      <th>Event</th>
                      <th>Status</th>
                      <th>IP Address</th>
                    </tr>
                  </thead>
                  <tbody>
                    {authHistory.map((ev) => (
                      <tr key={ev.id}>
                        <td className="rbac-mono">{formatTimestampIST(ev.timestamp)}</td>
                        <td>{ev.username}</td>
                        <td>{ev.role}</td>
                        <td>
                          <span
                            className={`rbac-pill ${
                              ev.action === "LOGIN"
                                ? "vis-organization"
                                : ev.action === "LOGOUT"
                                ? "vis-department"
                                : "vis-private"
                            }`}
                          >
                            {ev.action}
                          </span>
                        </td>
                        <td>{ev.status_code}</td>
                        <td className="rbac-mono">{ev.ip_address || "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </section>
  );
}
