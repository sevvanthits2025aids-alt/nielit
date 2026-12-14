import { createContext, useContext } from "react";

export const API_BASE = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:5055"
).trim().replace(/\/+$/, "");

export const AuthContext = createContext(null);

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside an AuthProvider");
  }
  return ctx;
}
