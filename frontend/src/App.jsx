import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import drawingSample from "../../images/machine1.jpeg";
import "./App.css";
import {
  AuditLogsPanel,
  DocumentAccessPanel,
  EmployeeActivityPanel,
  UserManagementPanel,
} from "./components/AdminPanel.jsx";
import { LoginPage } from "./components/LoginPage.jsx";
import { API_BASE, useAuth } from "./context/authContext";
import { formatTimestampIST } from "./utils/dateTime";

const API = API_BASE;
const CHUNK_PAGE_SIZE = 5;
const NAV_STORAGE_KEY = "industrial_ai_active_nav";

const excerptText = (text, limit = 380) => {
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (!clean) return "";
  if (clean.length <= limit) return clean;
  return `${clean.slice(0, limit).trim()}...`;
};

const formatPageLabel = (page) =>
  page === null || page === undefined || page === "" ? "Page not stored" : `PDF page ${page}`;

const iconPaths = {
  platform: (
    <>
      <path d="M4 20V4h16v16H4Z" />
      <path d="M8 16V9l4-3 4 3v7M8 12h8" />
    </>
  ),
  dashboard: (
    <>
      <rect x="3.5" y="3.5" width="7" height="7" rx="1" />
      <rect x="13.5" y="3.5" width="7" height="7" rx="1" />
      <rect x="3.5" y="13.5" width="7" height="7" rx="1" />
      <path d="M13.5 17h7" />
      <path d="M17 13.5v7" />
    </>
  ),
  documents: (
    <>
      <path d="M6 3.5h8l4 4V20.5H6z" />
      <path d="M14 3.5v4h4M9 12h6M9 16h6" />
    </>
  ),
  drawing: (
    <>
      <path d="M4 19.5 19.5 4l.5 4.5-11.5 11H4Z" />
      <path d="m12 7 5 5M4 16h4M16 4v4" />
    </>
  ),
  workflows: (
    <>
      <circle cx="6" cy="6" r="2" />
      <circle cx="18" cy="18" r="2" />
      <path d="M8 6h4a4 4 0 0 1 4 4v6M16 18h-4a4 4 0 0 1-4-4V8" />
    </>
  ),
  workspace: (
    <>
      <path d="M4 5h16M4 12h10M4 19h8" />
      <circle cx="18" cy="16" r="3" />
      <path d="m20.3 18.3 1.2 1.2" />
    </>
  ),
  arrow: (
    <>
      <path d="M7 17 17 7M7 7h10v10" />
    </>
  ),
  shield: (
    <>
      <path d="M12 3 19 6v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6l7-3Z" />
      <path d="m9 12 2 2 4-4" />
    </>
  ),
};

function Icon({ name, size = 18 }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      {iconPaths[name]}
    </svg>
  );
}

function App() {
  const {
    user,
    isAuthenticated,
    initializing,
    authFetch,
    refreshUser,
    logout,
    hasPermission,
    hasRole,
  } = useAuth();

  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [structuredAnalysis, setStructuredAnalysis] = useState(null);
  const [previewImageDataUrl, setPreviewImageDataUrl] = useState("");
  const [drawingZoom, setDrawingZoom] = useState(1);
  const [uploadStatus, setUploadStatus] = useState("");
  const [fileName, setFileName] = useState("");
  const [displayFileName, setDisplayFileName] = useState("");
  const [uploadVisibility, setUploadVisibility] = useState("private");
  const [searchScope, setSearchScope] = useState("all");
  const [loading, setLoading] = useState(false);
  const [activeNav, setActiveNav] = useState(() => {
    try {
      // On a popstate-driven reload history.state carries the page; prefer it.
      const fromHistory = window.history.state?.nav;
      if (fromHistory) return fromHistory;
      return sessionStorage.getItem(NAV_STORAGE_KEY) || "Platform";
    } catch {
      return "Platform";
    }
  });
  const [backendOnline, setBackendOnline] = useState(false);
  const [ollamaOnline, setOllamaOnline] = useState(false);
  const [healthChecked, setHealthChecked] = useState(false);
  const [healthDiagnostics, setHealthDiagnostics] = useState(null);
  const [authorizedDocuments, setAuthorizedDocuments] = useState([]);
  const [chatHistory, setChatHistory] = useState([]);
  const [recentDocuments, setRecentDocuments] = useState([]);
  const [documentReport, setDocumentReport] = useState(null);
  const [aiFindings, setAiFindings] = useState("");
  const [answerSources, setAnswerSources] = useState([]);
  const [chunkQuery, setChunkQuery] = useState("");
  const [chunkPage, setChunkPage] = useState(1);
  const [expandedChunks, setExpandedChunks] = useState({});
  const [pageViewer, setPageViewer] = useState(null);
  const [pageViewerZoom, setPageViewerZoom] = useState(1);

  const canUpload = hasPermission("upload_documents");
  const canViewUsers = hasRole("admin");
  const canViewAudit = hasRole("admin", "auditor");
  const canViewDiagnostics = hasPermission("view_system_diagnostics");
  const visibleFileLabel = displayFileName || fileName;

  // Synchronise activeNav with the browser History API so Back/Forward work.
  //
  // _navInitialised: false on the very first render so we replaceState (seed)
  //                  rather than pushState (which would create a duplicate entry).
  //
  // _navFromPopstate: set to true by the popstate handler before calling
  //                   setActiveNav, and cleared by the persistence effect after
  //                   it reads the flag.  This prevents the persistence effect
  //                   from calling pushState for a Back/Forward navigation —
  //                   the browser has already moved in its own history stack.
  const _navInitialised = useRef(false);
  const _navFromPopstate = useRef(false);
  // Mirrors _navFromPopstate but for the PDF viewer layer.
  // Set true before setPageViewer() calls that originate from popstate,
  // so the viewer effect does not re-push a history entry for a Back/Forward.
  const _viewerFromPopstate = useRef(false);

  useEffect(() => {
    try {
      sessionStorage.setItem(NAV_STORAGE_KEY, activeNav);
    } catch {
      // Ignore storage failures
    }
    try {
      if (!_navInitialised.current) {
        // Seed the initial history entry so Back never leaves the app.
        window.history.replaceState({ nav: activeNav, viewer: null }, "", window.location.href);
        _navInitialised.current = true;
      } else if (_navFromPopstate.current) {
        // This change came from the browser Back/Forward; history already moved.
        // Do not push — just clear the flag.
        _navFromPopstate.current = false;
      } else {
        // User-initiated navigation: record it in browser history.
        // viewer is null here because every page-change closes the viewer first.
        window.history.pushState({ nav: activeNav, viewer: null }, "", window.location.href);
      }
    } catch {
      // History API unavailable in some embedded environments — degrade silently.
      _navFromPopstate.current = false;
    }
  }, [activeNav]);

  // Listen for browser Back / Forward and update React state to match.
  useEffect(() => {
    const onPopState = (event) => {
      const page = event.state?.nav;
      if (page) {
        // Restore nav layer — signal to the nav effect not to pushState.
        _navFromPopstate.current = true;
        setActiveNav(page);
      }
      // Restore PDF viewer layer.
      // event.state.viewer is the serialisable viewer descriptor saved by
      // openSourcePage, or null/undefined when the viewer was closed.
      const savedViewer = event.state?.viewer ?? null;
      if (savedViewer) {
        // Viewer was open in this history entry: restore it.
        // imageUrl is a blob URL that no longer exists; show loading state
        // so the effect below can re-fetch the image.
        _viewerFromPopstate.current = true;
        setPageViewer({
          filename: savedViewer.filename,
          page: savedViewer.page,
          chunkId: savedViewer.chunkId,
          imageUrl: "",
          highlight: "",
          error: "",
          loading: true,
        });
      } else {
        // Viewer was closed in this history entry — close it now.
        _viewerFromPopstate.current = true;
        setPageViewer(null);
      }
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const readFileAsDataUrl = (file) =>
    new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
      reader.onerror = () => resolve("");
      reader.readAsDataURL(file);
    });

  const loadImageForPdf = async (srcUrl) => {
    if (!srcUrl) return null;
    let objectUrlToRevoke = "";
    try {
      let resolvedUrl = srcUrl;
      if (!srcUrl.startsWith("data:") && !srcUrl.startsWith("blob:")) {
        const res = await authFetch(srcUrl);
        if (!res.ok) return null;
        objectUrlToRevoke = URL.createObjectURL(await res.blob());
        resolvedUrl = objectUrlToRevoke;
      }
      const img = new Image();
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = reject;
        img.src = resolvedUrl;
      });
      const canvas = document.createElement("canvas");
      canvas.width = img.naturalWidth || img.width;
      canvas.height = img.naturalHeight || img.height;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);
      return {
        dataUrl: canvas.toDataURL("image/png"),
        width: canvas.width,
        height: canvas.height,
      };
    } catch {
      return null;
    } finally {
      if (objectUrlToRevoke) {
        URL.revokeObjectURL(objectUrlToRevoke);
      }
    }
  };

  const generatePDF = async (analysisText) => {
    const { default: jsPDF } = await import("jspdf");
    const doc = new jsPDF({ unit: "mm", format: "a4" });
    const pageWidth = doc.internal.pageSize.getWidth();
    const pageHeight = doc.internal.pageSize.getHeight();
    const margin = 15;
    const contentW = pageWidth - margin * 2;
    let y = 18;

    const addPageIfNeeded = (needed = 12) => {
      if (y + needed > pageHeight - 16) {
        doc.addPage();
        y = 18;
      }
    };

    const normalizePdfText = (value) =>
      String(value ?? "")
        .replace(/[\u2018\u2019]/g, "'")
        .replace(/[\u201c\u201d]/g, '"')
        .replace(/[\u2013\u2014\u2212]/g, "-")
        .replace(/\u2026/g, "...")
        .replace(/\u2022/g, "-")
        .replace(/\u00b0/g, " deg")
        .replace(/\u00b5/g, "u")
        .replace(/\u00d7/g, " x ")
        .replace(/\u2264/g, "<=")
        .replace(/\u2265/g, ">=")
        .replace(/\s+/g, " ")
        .replace(/[^\x20-\xff]+/g, " [non-Latin text] ")
        .replace(/(?:\s*\[non-Latin text\]\s*){2,}/g, " [non-Latin text] ")
        .replace(/\s+/g, " ")
        .trim();

    const wrapPdfText = (value, maxWidth) => {
      const wrapped = doc.splitTextToSize(normalizePdfText(value), maxWidth);
      return wrapped.flatMap((line) => {
        const hardWrapped = [];
        let current = "";
        const safeWidth = Math.max(0.5, maxWidth - 1);
        for (const word of line.split(/\s+/).filter(Boolean)) {
          const candidate = current ? `${current} ${word}` : word;
          if (doc.getTextWidth(candidate) <= safeWidth) {
            current = candidate;
            continue;
          }
          if (current) {
            hardWrapped.push(current);
            current = "";
          }

          let fragment = "";
          for (const character of Array.from(word)) {
            if (fragment && doc.getTextWidth(fragment + character) > safeWidth) {
              hardWrapped.push(fragment);
              fragment = character;
            } else {
              fragment += character;
            }
          }
          current = fragment;
        }
        if (current) hardWrapped.push(current);
        return hardWrapped.length ? hardWrapped : [" "];
      });
    };

    const drawHeaderBanner = (title) => {
      doc.setFillColor(23, 33, 43);
      doc.rect(0, 0, pageWidth, 28, "F");
      doc.setTextColor(255, 255, 255);
      doc.setFont("helvetica", "bold");
      doc.setFontSize(13);
      doc.text(title, pageWidth / 2, 12, {
        align: "center",
      });
      doc.setFont("helvetica", "normal");
      doc.setFontSize(8.5);
      doc.text(
        wrapPdfText(
          `Sovereign On-Premise AI Workbench  |  File: ${fileName || "Document"}  |  Generated: ${formatTimestampIST(new Date().toISOString())}`,
          contentW
        ),
        pageWidth / 2,
        20,
        { align: "center" }
      );
      doc.setTextColor(31, 41, 55);
      y = 35;
    };

    const drawSectionHeading = (title) => {
      addPageIfNeeded(14);
      y += 2;
      doc.setFillColor(238, 242, 246);
      doc.rect(margin, y - 4.5, contentW, 7, "F");
      doc.setFont("helvetica", "bold");
      doc.setFontSize(10.5);
      doc.setTextColor(23, 33, 43);
      doc.text(title, margin + 2, y + 0.5);
      doc.setTextColor(31, 41, 55);
      y += 6.5;
    };

    const drawKeyValue = (label, value) => {
      const textVal = String(value ?? "").trim();
      if (!textVal) return;
      doc.setFont("helvetica", "bold");
      doc.setFontSize(9.5);
      const labelText = `${normalizePdfText(label)}: `;
      const labelW = Math.min(54, doc.getTextWidth(labelText) + 2);
      const wrapped = wrapPdfText(textVal, contentW - labelW - 2);
      addPageIfNeeded(wrapped.length * 4.8 + 2);
      doc.text(labelText, margin + 1, y);
      doc.setFont("helvetica", "normal");
      doc.text(wrapped, margin + 1 + labelW, y);
      y += wrapped.length * 4.8 + 1.5;
    };

    const drawBulletList = (items) => {
      const list = Array.isArray(items) ? items.filter((x) => String(x || "").trim()) : [];
      if (!list.length) return;
      doc.setFont("helvetica", "normal");
      doc.setFontSize(9.5);
      list.forEach((item) => {
        const wrapped = wrapPdfText(item, contentW - 7);
        addPageIfNeeded(wrapped.length * 4.8 + 1.5);
        doc.text("-", margin + 2, y);
        doc.text(wrapped, margin + 6, y);
        y += wrapped.length * 4.8 + 1.5;
      });
    };

    const drawTable = (headers, rows, colWidths) => {
      if (!rows.length) return;
      const rowPad = 2;
      const cellPad = 2;
      const lineH = 4.4;
      const columnCount = Math.max(headers.length, ...rows.map((row) => row.length));
      const requestedWidths = Array.from({ length: columnCount }, (_, index) => {
        const width = Number(colWidths[index]);
        return Number.isFinite(width) && width > 0 ? width : 1;
      });
      const widthTotal = requestedWidths.reduce((sum, width) => sum + width, 0);
      const fittedWidths = requestedWidths.map((width, index) =>
        index === columnCount - 1
          ? contentW -
            requestedWidths
              .slice(0, index)
              .reduce((sum, previous) => sum + (contentW * previous) / widthTotal, 0)
          : (contentW * width) / widthTotal
      );

      const drawHeaderRow = () => {
        const headerLines = Array.from({ length: columnCount }, (_, index) =>
          wrapPdfText(
            headers[index] ?? "",
            Math.max(1, fittedWidths[index] - cellPad * 2)
          )
        );
        const headerHeight = Math.max(1, ...headerLines.map((lines) => lines.length)) * lineH + rowPad * 2;
        addPageIfNeeded(headerHeight);
        doc.setFillColor(23, 33, 43);
        doc.rect(margin, y - 3.5, contentW, headerHeight, "F");
        doc.setDrawColor(215, 222, 230);
        doc.setFont("helvetica", "bold");
        doc.setFontSize(8.8);
        doc.setTextColor(255, 255, 255);
        let x = margin;
        headerLines.forEach((lines, index) => {
          doc.rect(x, y - 3.5, fittedWidths[index], headerHeight, "S");
          doc.text(lines.length ? lines : [" "], x + cellPad, y + 0.5);
          x += fittedWidths[index];
        });
        doc.setTextColor(31, 41, 55);
        y += headerHeight;
      };

      drawHeaderRow();
      doc.setFont("helvetica", "normal");
      doc.setFontSize(8.8);

      rows.forEach((row, rIdx) => {
        const cellLines = Array.from({ length: columnCount }, (_, index) =>
          wrapPdfText(
            row[index] ?? "",
            Math.max(1, fittedWidths[index] - cellPad * 2)
          )
        );
        const totalLines = Math.max(1, ...cellLines.map((lines) => lines.length));
        let lineOffset = 0;

        while (lineOffset < totalLines) {
          const availableHeight = pageHeight - 16 - y;
          const linesPerPage = Math.floor((availableHeight - rowPad * 2) / lineH);
          if (linesPerPage < 1) {
            doc.addPage();
            y = 18;
            drawHeaderRow();
            doc.setFont("helvetica", "normal");
            doc.setFontSize(8.8);
            continue;
          }

          const segmentLines = Math.min(linesPerPage, totalLines - lineOffset);
          const rowHeight = segmentLines * lineH + rowPad * 2;
          if (rIdx % 2 === 1) {
            doc.setFillColor(248, 250, 252);
            doc.rect(margin, y - 3.5, contentW, rowHeight, "F");
          }

          doc.setDrawColor(215, 222, 230);
          let x = margin;
          cellLines.forEach((lines, index) => {
            doc.rect(x, y - 3.5, fittedWidths[index], rowHeight, "S");
            const visibleLines = lines.slice(lineOffset, lineOffset + segmentLines);
            if (visibleLines.length) {
              doc.text(visibleLines, x + cellPad, y + 0.5);
            }
            x += fittedWidths[index];
          });
          y += rowHeight;
          lineOffset += segmentLines;

          if (lineOffset < totalLines) {
            doc.addPage();
            y = 18;
            drawHeaderRow();
            doc.setFont("helvetica", "normal");
            doc.setFontSize(8.8);
          }
        }
      });
      y += 2;
    };

    drawHeaderBanner(
      structuredAnalysis
        ? "INDUSTRIAL ENGINEERING DRAWING ANALYSIS REPORT"
        : "INDUSTRIAL AI ANALYSIS REPORT"
    );

    if (structuredAnalysis) {
      const s = structuredAnalysis;
      const isPresent = (v) =>
        v && !String(v).toLowerCase().startsWith("not present in drawing");

      drawSectionHeading("1. Drawing Identification");
      drawKeyValue("Drawing Title", s.drawing_title);
      drawKeyValue("Drawing Category", s.drawing_type);
      drawKeyValue("Drawing Number", s.drawing_number);
      if (isPresent(s.part_number)) drawKeyValue("Part Number", s.part_number);

      drawSectionHeading("2. Machine / Equipment Identification");
      drawKeyValue("Machine Represented", s.machine_name);
      drawKeyValue("Manufacturing Machine", s.manufacturing_machine);

      drawSectionHeading("3. Component Identification");
      drawKeyValue("Component / Part Name", s.component_name);

      drawSectionHeading("4. Drawing Overview");
      drawKeyValue("Units", s.units);
      drawKeyValue("Scale", s.scale);
      drawKeyValue("Sheet Format", s.sheet_format);
      drawKeyValue("Overall Dimensions", s.overall_dimensions);
      const views = [...(s.orthographic_views || []), ...(s.section_views || [])];
      if (views.length) drawKeyValue("Views Present", views.join(", "));

      if (isPresent(s.material)) {
        drawSectionHeading("5. Material Specifications");
        drawKeyValue("Material", s.material);
      }

      const dimRows = [];
      (s.dimensions || []).forEach((d, i) => {
        dimRows.push([String(i + 1), d, s.units || "mm"]);
      });
      (s.thread_specs || []).forEach((t) => {
        dimRows.push([String(dimRows.length + 1), `Thread: ${t}`, "Standard"]);
      });
      (s.hole_specs || []).forEach((h) => {
        dimRows.push([String(dimRows.length + 1), `Hole: ${h}`, s.units || "mm"]);
      });
      if (dimRows.length) {
        drawSectionHeading("6. Complete Extracted Dimensions & Feature Specs");
        drawTable(["#", "Feature / Dimension Callout", "Units / Type"], dimRows, [14, 130, 36]);
      }

      const tolRows = [];
      (s.tolerances || []).forEach((t) => tolRows.push(["Tolerance", t]));
      (s.gdt || []).forEach((g) => tolRows.push(["GD&T", g]));
      if (isPresent(s.welding_symbols)) tolRows.push(["Welding", s.welding_symbols]);
      if (tolRows.length) {
        drawSectionHeading("7. Tolerances & GD&T");
        drawTable(["Category", "Specification"], tolRows, [38, 142]);
      }

      if (isPresent(s.surface_finish) || (s.manufacturing_symbols || []).length) {
        drawSectionHeading("8. Surface Finish & Manufacturing Symbols");
        if (isPresent(s.surface_finish)) drawKeyValue("Surface Finish", s.surface_finish);
        if ((s.manufacturing_symbols || []).length) {
          drawKeyValue("Symbols", s.manufacturing_symbols.join(", "));
        }
      }

      if ((s.manufacturing_process || []).length) {
        drawSectionHeading("9. Manufacturing Processes");
        drawBulletList(s.manufacturing_process);
      }

      if ((s.technical_annotations || []).length) {
        drawSectionHeading("10. Technical Annotations");
        drawBulletList(s.technical_annotations);
      }

      const tbEntries = Object.entries(s.title_block || {});
      if (tbEntries.length) {
        drawSectionHeading("11. Title Block Information");
        drawTable(
          ["Field", "Value"],
          tbEntries.map(([k, v]) => [k, v]),
          [55, 125]
        );
      }

      drawSectionHeading("12. Component Functionality");
      drawKeyValue("Purpose / Function", s.component_function);

      drawSectionHeading("13. Engineering Interpretation");
      drawKeyValue(
        "Summary",
        `Categorized as ${s.drawing_type}. Machine represented: ${s.machine_name}. ` +
          `Manufacturing equipment: ${s.manufacturing_machine}. ` +
          `Primary material: ${s.material}.`
      );

      if ((s.supporting_evidence || []).length) {
        drawSectionHeading("14. Supporting Evidence");
        drawBulletList(s.supporting_evidence);
      }

      const confEntries = Object.entries(s.confidence || {});
      if (confEntries.length) {
        drawSectionHeading("15. Extraction Confidence");
        drawTable(
          ["Domain", "Confidence / Verification"],
          confEntries.map(([k, v]) => [k.replace(/_/g, " "), v]),
          [68, 112]
        );
      }

      const imgSrc =
        previewImageDataUrl || (fileName ? `${API}/image/${encodeURIComponent(fileName)}` : "");
      const loadedImg = await loadImageForPdf(imgSrc);
      if (loadedImg) {
        const aspect = loadedImg.height / Math.max(1, loadedImg.width);
        let drawW = contentW;
        let drawH = drawW * aspect;
        const maxImgH = 115;
        if (drawH > maxImgH) {
          drawH = maxImgH;
          drawW = drawH / aspect;
        }
        addPageIfNeeded(drawH + 20);
        drawSectionHeading("16. Original Engineering Drawing Image");
        const xCentered = margin + (contentW - drawW) / 2;
        doc.addImage(loadedImg.dataUrl, "PNG", xCentered, y, drawW, drawH);
        y += drawH + 5;
      }
    } else if (documentReport) {
      const info = documentReport;
      const pageCount = info.pages ?? (info.page_texts || []).length;
      const seconds = info.processing_time_seconds;

      drawSectionHeading("1. Document Information");
      drawKeyValue("Filename", info.filename || fileName);
      drawKeyValue("Total PDF pages", pageCount);
      if (typeof seconds === "number") {
        drawKeyValue("Processing time", `${seconds.toFixed(2)} seconds`);
      }

      drawSectionHeading("2. Extraction Summary");
      drawKeyValue(
        "Summary",
        String(info.summary || "No extraction summary was returned.").replace(/\s+/g, " ").trim()
      );

      drawSectionHeading("3. Page-wise Important Excerpts");
      const pageRows = (info.page_texts || [])
        .filter((page) => String(page?.text || "").trim())
        .map((page) => [formatPageLabel(page.page), excerptText(page.text, 320)]);
      if (pageRows.length) {
        drawTable(["PDF page", "Important excerpt"], pageRows, [32, 148]);
      } else {
        drawKeyValue("Pages", "No extracted page text was available.");
      }

      drawSectionHeading("4. AI Findings");
      const findings = String(aiFindings || "").trim();
      const findingText = findings
        ? findings.replace(/\*\*/g, "").replace(/^#{1,6}\s*/gm, "")
        : "No question has been asked yet. Ask Industrial AI about this document to add findings.";
      doc.setFont("helvetica", "normal");
      doc.setFontSize(9.5);
      wrapPdfText(findingText, contentW).forEach((line) => {
        addPageIfNeeded(6);
        doc.text(line, margin, y);
        y += 4.8;
      });
      y += 2;

      drawSectionHeading("5. Supporting Source Evidence");
      if (!answerSources.length) {
        drawKeyValue(
          "Sources",
          "No source references yet. Evidence will appear after a question is answered."
        );
      } else {
        answerSources.forEach((source, index) => {
          drawKeyValue(
            "Reference",
            `${index + 1}. ${source.display_name || source.source || info.filename || "Uploaded document"}`
          );
          drawKeyValue("PDF page", formatPageLabel(source.page));
          drawKeyValue("Evidence", excerptText(source.text, 480));
        });
      }
    } else {
      const rawLines = String(analysisText || "")
        .replace(/\r/g, "")
        .split("\n");

      rawLines.forEach((rawLine) => {
        let line = rawLine.trim();
        if (!line) {
          y += 3.5;
          return;
        }
        line = normalizePdfText(line)
          .replace(/\*\*/g, "")
          .replace(/__/g, "")
          .replace(/^#{1,6}\s*/, "");

        const headingMatch = line.match(/^\d+\.\s+(.+)$/);
        if (headingMatch) {
          addPageIfNeeded(14);
          y += 2;
          doc.setFont("helvetica", "bold");
          doc.setFontSize(11);
          doc.text(headingMatch[0], margin, y);
          y += 6.5;
          doc.setFont("helvetica", "normal");
          doc.setFontSize(10);
          return;
        }

        const bulletMatch = line.match(/^[-*]\s*(.+)$/);
        if (bulletMatch) {
          const wrapped = wrapPdfText(bulletMatch[1], contentW - 8);
          addPageIfNeeded(wrapped.length * 5 + 2);
          doc.text("-", margin, y);
          doc.text(wrapped, margin + 6, y);
          y += wrapped.length * 5 + 2;
          return;
        }

        const wrapped = wrapPdfText(line, contentW);
        addPageIfNeeded(wrapped.length * 5 + 2);
        doc.text(wrapped, margin, y);
        y += wrapped.length * 5 + 2;
      });
    }

    const totalPages = doc.getNumberOfPages();
    for (let p = 1; p <= totalPages; p++) {
      doc.setPage(p);
      doc.setFont("helvetica", "normal");
      doc.setFontSize(8);
      doc.setTextColor(110, 118, 128);
      doc.text(
        wrapPdfText(
          `Generated by Sovereign On-Premise Agentic AI Workbench  |  Page ${p} of ${totalPages}`,
          contentW
        ),
        pageWidth / 2,
        pageHeight - 8,
        { align: "center" }
      );
    }

    doc.save("Industrial_AI_Analysis_Report.pdf");
  };

  const loadAuthorizedDocuments = useCallback(async () => {
    if (!isAuthenticated || user?.must_change_password) {
      setAuthorizedDocuments([]);
      return;
    }
    try {
      const res = await authFetch("/auth/documents");
      if (!res.ok) return;
      const data = await res.json();
      const docs = Array.isArray(data.documents) ? data.documents : [];
      setAuthorizedDocuments(docs);

      const preferred = data.active_document || docs[0]?.storage_name || "";
      if (preferred) {
        const matched = docs.find((d) => d.storage_name === preferred) || docs[0];
        setFileName((prev) => prev || matched.storage_name);
        setDisplayFileName((prev) => prev || matched.display_name || matched.storage_name);
        setUploadStatus((prev) => prev || "Authorized document loaded");
        setRecentDocuments((prev) => {
          if (prev.length > 0) return prev;
          return docs.slice(0, 5).map((d) => ({
            filename: d.storage_name,
            displayName: d.display_name || d.storage_name,
            status: `${d.visibility} · ${d.doc_type}`,
          }));
        });
      }
    } catch {
      // Handled gracefully by offline status indicators
    }
  }, [authFetch, isAuthenticated, user?.must_change_password]);

  useEffect(() => {
    let active = true;
    let retryTimer = null;
    let wasOffline = false;

    const checkHealth = async () => {
      try {
        const res = isAuthenticated && !user?.must_change_password
          ? await authFetch("/health")
          : await fetch(`${API}/health`);
        const data = await res.json();
        if (!active) return;
        const backendReachable = Boolean(data.backend_reachable ?? res.ok);
        const aiServiceAvailable = Boolean(data.ai_service_available ?? data.ollama_reachable);
        const recovered = wasOffline && backendReachable;
        wasOffline = !backendReachable;
        setBackendOnline(backendReachable);
        setOllamaOnline(aiServiceAvailable);
        setHealthChecked(true);
        if (isAuthenticated && !user?.must_change_password && data.model) {
          setHealthDiagnostics(data);
        } else {
          setHealthDiagnostics(null);
        }
        if (isAuthenticated && !user?.must_change_password && data.active_document) {
          setFileName((prev) => prev || data.active_document);
          setUploadStatus((prev) => prev || "Active document loaded");
        }
        if (recovered && isAuthenticated && !user?.must_change_password) {
          refreshUser().catch(() => {});
          loadAuthorizedDocuments();
        }
        if ((!backendReachable || !aiServiceAvailable) && active) {
          retryTimer = window.setTimeout(checkHealth, 5000);
        }
      } catch (err) {
        if (!active) return;
        console.error("Health check failed:", err);
        wasOffline = true;
        setBackendOnline(false);
        setOllamaOnline(false);
        setHealthChecked(true);
        setHealthDiagnostics(null);
        retryTimer = window.setTimeout(checkHealth, 3000);
      }
    };

    const handleFocus = () => {
      if (!active) return;
      checkHealth();
    };

    checkHealth();
    window.addEventListener("focus", handleFocus);
    return () => {
      active = false;
      if (retryTimer) window.clearTimeout(retryTimer);
      window.removeEventListener("focus", handleFocus);
    };
  }, [authFetch, isAuthenticated, user?.must_change_password, loadAuthorizedDocuments, refreshUser]);

  useEffect(() => {
    if (!isAuthenticated || user?.must_change_password) {
      return undefined;
    }
    let active = true;
    authFetch("/auth/documents")
      .then(async (res) => {
        if (!res.ok || !active) return;
        const data = await res.json();
        if (!active) return;
        const docs = Array.isArray(data.documents) ? data.documents : [];
        setAuthorizedDocuments(docs);
        const preferred = data.active_document || docs[0]?.storage_name || "";
        if (preferred) {
          const matched = docs.find((d) => d.storage_name === preferred) || docs[0];
          setFileName((prev) => prev || matched.storage_name);
          setDisplayFileName((prev) => prev || matched.display_name || matched.storage_name);
          setUploadStatus((prev) => prev || "Authorized document loaded");
          setRecentDocuments((prev) => {
            if (prev.length > 0) return prev;
            return docs.slice(0, 5).map((d) => ({
              filename: d.storage_name,
              displayName: d.display_name || d.storage_name,
              status: `${d.visibility} · ${d.doc_type}`,
            }));
          });
        }
      })
      .catch(() => {
        // Handled by status indicators
      });
    return () => {
      active = false;
    };
  }, [authFetch, isAuthenticated, user?.must_change_password]);

  const parseApiResponse = async (response) => {
    const text = await response.text();
    try {
      return text ? JSON.parse(text) : {};
    } catch {
      return { error: text || `HTTP ${response.status}` };
    }
  };

  const handleSelectAuthorizedDocument = async (storageName, displayName) => {
    setFileName(storageName);
    setDisplayFileName(displayName || storageName);
    setUploadStatus("Selected from authorized workspace library");
    setAnswer("");
    setAiFindings("");
    setAnswerSources([]);
    setStructuredAnalysis(null);
    setDocumentReport(null);
    setPreviewImageDataUrl("");

    const docMeta = authorizedDocuments.find((d) => d.storage_name === storageName);
    if (docMeta?.doc_type === "drawing_image") {
      try {
        const res = await authFetch(`/image/${encodeURIComponent(storageName)}`);
        if (res.ok) {
          const blob = await res.blob();
          const dataUrl = await readFileAsDataUrl(blob);
          setPreviewImageDataUrl(dataUrl);
        }
      } catch {
        // Preview unavailable
      }
    } else if (docMeta?.doc_type === "pdf") {
      try {
        const res = await authFetch(`/summary/${encodeURIComponent(storageName)}`);
        if (res.ok) {
          const data = await res.json();
          if (data.summary) setAnswer(data.summary);
        }
      } catch {
        // Summary optional
      }
    }
  };

  const handleLogout = async () => {
    closePageViewer();
    await logout();
    setQuestion("");
    setAnswer("");
    setStructuredAnalysis(null);
    setPreviewImageDataUrl("");
    setUploadStatus("");
    setFileName("");
    setDisplayFileName("");
    setSearchScope("all");
    setAuthorizedDocuments([]);
    setHealthDiagnostics(null);
    setChatHistory([]);
    setRecentDocuments([]);
    setDocumentReport(null);
    setAiFindings("");
    setAnswerSources([]);
    setActiveNav("Dashboard");
  };

  const askAI = async () => {
    if (!question.trim()) return;

    const submittedQuestion = question.trim();
    const effectiveScope = searchScope === "single" && fileName ? "single" : "all";
    const requestController = new AbortController();
    const requestTimeout = window.setTimeout(() => requestController.abort(), 1800000);
    setLoading(true);
    setAnswer("");
    setAiFindings("");
    setAnswerSources([]);
    setStructuredAnalysis(null);

    try {
      const requestPayload = {
        question: submittedQuestion,
        scope: effectiveScope,
        stream: true,
      };
      if (effectiveScope === "single") {
        requestPayload.source = fileName;
      }

      const response = await authFetch("/ask", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        signal: requestController.signal,
        body: JSON.stringify(requestPayload),
      });

      if (!response.ok) {
        const data = await parseApiResponse(response);
        setBackendOnline(true);
        const errorMessage =
          response.status === 401
            ? "Your session expired. Sign in again to continue."
            : response.status === 403
            ? "Access denied to the selected document."
            : response.status === 400
            ? "Select or add an authorized document and try the question again."
            : response.status === 404
            ? "No matching content was found in the selected document."
            : typeof data.error === "string" && data.error.trim()
            ? data.error.trim()
            : "The AI request could not be completed. Please try again or contact your system administrator.";
        console.error("AI request failed:", data.error || response.status);
        setAnswer(errorMessage);
        setChatHistory((history) => [
          { question: submittedQuestion, answer: errorMessage, sources: [] },
          ...history,
        ]);
        return;
      }

      setBackendOnline(true);
      const contentType = (response.headers.get("content-type") || "").toLowerCase();
      let data = null;

      if (contentType.includes("application/x-ndjson") && response.body) {
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let streamedText = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() ?? "";
          for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line) continue;
            let eventData;
            try {
              eventData = JSON.parse(line);
            } catch {
              continue;
            }
            if (eventData.type === "metadata") {
              setOllamaOnline(true);
              if (Array.isArray(eventData.sources)) {
                setAnswerSources(eventData.sources);
              }
            } else if (eventData.type === "token") {
              streamedText += eventData.content || "";
              setAnswer(streamedText);
            } else if (eventData.type === "error") {
              throw new Error(eventData.error || "Local AI streaming failed.");
            } else if (eventData.type === "done") {
              data = eventData;
            }
          }
        }
        if (buffer.trim()) {
          try {
            const tailEvent = JSON.parse(buffer.trim());
            if (tailEvent.type === "done") data = tailEvent;
          } catch {
            // Ignore trailing partial text
          }
        }
        if (!data) {
          data = { answer: streamedText, retrieved_chunks: 0, sources: [] };
        }
      } else {
        data = await parseApiResponse(response);
      }

      const answerText = typeof data.answer === "string" ? data.answer.trim() : "";
      const sources = Array.isArray(data.sources) ? data.sources : [];

      if (!answerText) {
        setOllamaOnline(false);
        const errorMessage =
          "The local AI service returned an empty answer. Please try again or check system availability.";
        setAnswer(errorMessage);
        setChatHistory((history) => [
          { question: submittedQuestion, answer: errorMessage, sources: [] },
          ...history,
        ]);
        return;
      }

      setOllamaOnline(true);
      const timings = data.timings_seconds || {};
      const totalSec = timings.total_processing_time;
      const retSec = timings.chromadb_retrieval;
      const ttftSec = timings.ttft_seconds;
      const llmSec = timings.text_llm_inference || timings.autogen_agent_execution;
      const searchedDocs = data.searched_documents_count;

      const metricParts = [];
      if (typeof totalSec === "number") metricParts.push(`Completed in ${totalSec.toFixed(2)}s`);
      if (typeof retSec === "number") metricParts.push(`retrieval ${retSec.toFixed(3)}s`);
      if (typeof ttftSec === "number" && ttftSec > 0) metricParts.push(`first token ${ttftSec.toFixed(2)}s`);
      if (typeof llmSec === "number" && llmSec > 0) metricParts.push(`LLM ${llmSec.toFixed(2)}s`);
      if (typeof searchedDocs === "number" && data.search_scope === "company_wide") {
        metricParts.push(`${searchedDocs} authorized docs`);
      }

      const timingNote = metricParts.length ? `\n\n---\n*${metricParts.join(" · ")}*` : "";
      const finalSources = sources;
      setAnswer(`${answerText}${timingNote}`);
      setAiFindings(answerText);
      setAnswerSources(finalSources);
      setChatHistory((history) => [
        {
          question: submittedQuestion,
          answer: answerText,
          sources: finalSources,
        },
        ...history,
      ]);
    } catch (error) {
      const timedOut = error?.name === "AbortError";
      if (!timedOut) setBackendOnline(false);
      const errorMessage = timedOut
        ? "The local AI request timed out. Check Ollama and backend availability, then try again."
        : `Unable to connect to the private AI service. Check system availability and try again. (${error.message})`;
      setAnswer(errorMessage);
      setChatHistory((history) => [
        { question: submittedQuestion, answer: errorMessage, sources: [] },
        ...history,
      ]);
      console.error(error);
    } finally {
      window.clearTimeout(requestTimeout);
      setLoading(false);
    }
  };

  const uploadDocument = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    if (!canUpload) {
      setUploadStatus("Access denied: your role does not permit document uploads.");
      event.target.value = "";
      return;
    }

    const lowerName = file.name.toLowerCase();
    const isPDF = file.type === "application/pdf" || lowerName.endsWith(".pdf");
    const isText = file.type === "text/plain" || lowerName.endsWith(".txt");
    const endpoint = isPDF
      ? "/upload-pdf"
      : isText
      ? "/upload-text"
      : "/upload";

    setDisplayFileName(file.name);
    setFileName(file.name);
    setUploadStatus("Processing document...");
    setLoading(true);
    setAnswer("");
    setAiFindings("");
    setAnswerSources([]);
    setDocumentReport(null);
    setChunkQuery("");
    setChunkPage(1);
    setExpandedChunks({});
    setPageViewer(null);
    setStructuredAnalysis(null);
    setDrawingZoom(1);
    if (!isPDF && !isText) {
      const localDataUrl = await readFileAsDataUrl(file);
      setPreviewImageDataUrl(localDataUrl);
    } else {
      setPreviewImageDataUrl("");
    }

    const formData = new FormData();
    formData.append("file", file);
    formData.append("visibility", uploadVisibility);

    try {
      const response = await authFetch(endpoint, {
        method: "POST",
        body: formData,
      });

      const data = await parseApiResponse(response);

      if (!response.ok) {
        setBackendOnline(true);
        console.error("Document upload failed:", data.error || response.status);
        throw new Error(
          data.error ||
            "The document could not be processed. Check that the file is supported and your permissions are valid."
        );
      }

      setBackendOnline(true);
      const storageFilename = data.filename || file.name;
      const friendlyName = data.display_name || file.name;
      setFileName(storageFilename);
      setDisplayFileName(friendlyName);

      const totalSec = data.timings_seconds?.total_processing_time;
      const statusSuffix =
        typeof totalSec === "number" ? ` (${totalSec.toFixed(2)}s)` : "";
      const completionMessage = isPDF
        ? "Document ready for review"
        : isText
        ? "Text document ready for knowledge discovery"
        : "Drawing analysis complete";
      setUploadStatus(`${completionMessage}${statusSuffix}`);
      setRecentDocuments((documents) => [
        {
          filename: storageFilename,
          displayName: friendlyName,
          status: isPDF ? "Ready for review" : isText ? "Ready for discovery" : "Analysis complete",
          pages: isPDF ? data.pages ?? (data.page_texts || []).length : undefined,
        },
        ...documents.filter((document) => document.filename !== storageFilename),
      ].slice(0, 5));
      setStructuredAnalysis(data.structured_analysis || null);
      setAnswer(
        isPDF
          ? data.summary || "Document is ready. Review the extracted text and source references below."
          : isText
          ? "This text document is ready for questions in your workspace."
          : data.analysis || "Drawing analysis completed."
      );
      if (isPDF) {
        setDocumentReport({
          filename: storageFilename,
          displayName: friendlyName,
          pages: data.pages ?? (data.page_texts || []).length,
          chunks: data.chunks ?? (data.indexed_chunks || []).length,
          processing_time_seconds:
            data.processing_time_seconds ?? data.timings_seconds?.total_processing_time,
          summary: data.summary || "",
          page_texts: Array.isArray(data.page_texts) ? data.page_texts : [],
          indexed_chunks: Array.isArray(data.indexed_chunks) ? data.indexed_chunks : [],
          cache_hit: Boolean(data.cache_hit),
        });
      }
      await loadAuthorizedDocuments();
    } catch (error) {
      const isNetworkError = error instanceof TypeError;
      if (isNetworkError) {
        setBackendOnline(false);
      }
      setUploadStatus(
        isNetworkError
          ? `Unable to connect to the private document service. Check system availability and try again. (${error.message})`
          : `Document processing failed: ${error.message}`
      );
      console.error(error);
    } finally {
      setLoading(false);
      event.target.value = "";
    }
  };

  const closePageViewer = () => {
    setPageViewer((current) => {
      if (current?.imageUrl) URL.revokeObjectURL(current.imageUrl);
      return null;
    });
    // Update the current history entry to record viewer=null so Forward
    // navigation can restore the closed state correctly.  Only do this when
    // _viewerFromPopstate is false (i.e. the close was user-initiated, not
    // triggered by our own popstate handler — in that case history has
    // already moved).
    if (!_viewerFromPopstate.current) {
      try {
        const current = window.history.state || {};
        window.history.replaceState(
          { ...current, viewer: null },
          "",
          window.location.href,
        );
      } catch {
        // Degrade silently
      }
    }
    _viewerFromPopstate.current = false;
  };

  const openSourcePage = async (source) => {
    const pageNumber = Number(source?.page);
    const sourceName = source?.source || documentReport?.filename || fileName;
    if (!sourceName || !Number.isInteger(pageNumber) || pageNumber < 1) return;
    if (source?.document_type && source.document_type !== "pdf") return;

    // Close any existing viewer without touching history (we're about to push
    // a new entry that supersedes the current one).
    setPageViewer((current) => {
      if (current?.imageUrl) URL.revokeObjectURL(current.imageUrl);
      return null;
    });

    // Serialisable viewer descriptor (no blob URL) stored in history state so
    // Back then Forward can restore it.
    const viewerDescriptor = {
      filename: sourceName,
      page: pageNumber,
      chunkId: source?.chunk_id || "",
    };

    // Push a new history entry that records this viewer open.  nav carries the
    // current page so Back from here restores nav correctly.
    try {
      const currentNav = window.history.state?.nav || activeNav;
      window.history.pushState(
        { nav: currentNav, viewer: viewerDescriptor },
        "",
        window.location.href,
      );
    } catch {
      // Degrade silently
    }

    setPageViewer({
      filename: sourceName,
      page: pageNumber,
      chunkId: source?.chunk_id || "",
      imageUrl: "",
      highlight: "",
      error: "",
      loading: true,
    });
    setPageViewerZoom(1);

    try {
      const params = new URLSearchParams();
      if (source?.chunk_id) params.set("chunk_id", source.chunk_id);
      const response = await authFetch(
        `/pdf-page/${encodeURIComponent(sourceName)}/${pageNumber}?${params.toString()}`
      );
      if (!response.ok) {
        const data = await parseApiResponse(response);
        console.error("PDF source page could not be opened:", data.error || response.status);
        throw new Error(data.error || "This source page could not be opened. Try again or choose another reference.");
      }
      const highlight = response.headers.get("X-Highlight") || "none";
      const imageUrl = URL.createObjectURL(await response.blob());
      setPageViewer({
        filename: sourceName,
        page: pageNumber,
        chunkId: source?.chunk_id || "",
        imageUrl,
        highlight,
        error: "",
        loading: false,
      });
    } catch (error) {
      setPageViewer({
        filename: sourceName,
        page: pageNumber,
        chunkId: source?.chunk_id || "",
        imageUrl: "",
        highlight: "miss",
        error: error.message,
        loading: false,
      });
    }
  };

  // When the PDF viewer is restored from browser Back/Forward (loading:true,
  // imageUrl:""), re-fetch the page image so the viewer is fully usable again.
  // Blob URLs cannot survive history navigation so we always re-request.
  useEffect(() => {
    if (!pageViewer || !pageViewer.loading || pageViewer.imageUrl) return;
    let cancelled = false;
    (async () => {
      try {
        const params = new URLSearchParams();
        if (pageViewer.chunkId) params.set("chunk_id", pageViewer.chunkId);
        const response = await authFetch(
          `/pdf-page/${encodeURIComponent(pageViewer.filename)}/${pageViewer.page}?${params.toString()}`
        );
        if (cancelled) return;
        if (!response.ok) {
          const data = await parseApiResponse(response);
          throw new Error(data.error || "Could not reload source page.");
        }
        const highlight = response.headers.get("X-Highlight") || "none";
        const imageUrl = URL.createObjectURL(await response.blob());
        if (cancelled) { URL.revokeObjectURL(imageUrl); return; }
        setPageViewer((prev) =>
          prev ? { ...prev, imageUrl, highlight, error: "", loading: false } : prev
        );
      } catch (err) {
        if (cancelled) return;
        setPageViewer((prev) =>
          prev ? { ...prev, imageUrl: "", highlight: "miss", error: err.message, loading: false } : prev
        );
      }
    })();
    return () => { cancelled = true; };
  }, [pageViewer?.loading, pageViewer?.filename, pageViewer?.page, pageViewer?.chunkId]);
  // authFetch and parseApiResponse are stable references from context — omitted
  // from deps intentionally to avoid re-running on unrelated context re-renders.

  const indexedChunks = documentReport?.indexed_chunks || [];
  const normalizedChunkQuery = chunkQuery.trim().toLowerCase();
  const filteredChunks = indexedChunks.filter((chunk) => {
    if (!normalizedChunkQuery) return true;
    const haystack = `${chunk.page ?? ""} ${chunk.text || ""}`.toLowerCase();
    return haystack.includes(normalizedChunkQuery);
  });
  const chunkPageCount = Math.max(1, Math.ceil(filteredChunks.length / CHUNK_PAGE_SIZE));
  const safeChunkPage = Math.min(chunkPage, chunkPageCount);
  const visibleChunks = filteredChunks.slice(
    (safeChunkPage - 1) * CHUNK_PAGE_SIZE,
    safeChunkPage * CHUNK_PAGE_SIZE
  );
  const uploadFailed =
    uploadStatus.startsWith("Document processing failed") ||
    uploadStatus.startsWith("Unable to connect");

  const navigation = useMemo(() => {
    const base = [
      { icon: "platform", label: "Platform" },
      { icon: "dashboard", label: "Dashboard" },
      { icon: "documents", label: "Documents" },
      { icon: "drawing", label: "Drawing Analysis" },
      { icon: "workflows", label: "AI Workflows" },
      { icon: "workspace", label: "AI Workspace" },
      { icon: "documents", label: "Document Access" },
    ];
    if (canViewUsers) {
      base.push({ icon: "shield", label: "User Management" });
      base.push({ icon: "workspace", label: "Employee Activity" });
    }
    if (canViewAudit) {
      base.push({ icon: "shield", label: "Audit Logs" });
    }
    return base;
  }, [canViewUsers, canViewAudit]);

  const effectiveNav = navigation.some((item) => item.label === activeNav)
    ? activeNav
    : "Dashboard";

  if (initializing) {
    return (
      <div className="auth-shell">
        <div className="auth-container" style={{ justifyItems: "center", gridTemplateColumns: "1fr" }}>
          <div className="auth-card" style={{ textAlign: "center", maxWidth: "420px" }}>
            <span className="auth-eyebrow">VERIFYING LOCAL SESSION</span>
            <h2 style={{ marginTop: "12px" }}>Industrial AI Workbench</h2>
            <p style={{ marginTop: "8px", color: "#93a3ae" }}>Validating your on-premise authentication token...</p>
          </div>
        </div>
      </div>
    );
  }

  if (effectiveNav !== "Platform" && (!isAuthenticated || user?.must_change_password)) {
    return (
      <LoginPage
        onBackToPlatform={() => setActiveNav("Platform")}
        backendOnline={backendOnline}
        ollamaOnline={ollamaOnline}
      />
    );
  }

  return (
    <div className="app" data-view={effectiveNav.toLowerCase().replace(/\s+/g, "-")}>

      {/* Hidden upload */}
      <input
        id="fileInput"
        type="file"
        accept={activeNav === "Documents" ? ".txt,.pdf" : ".jpg,.jpeg,.png,.webp,.pdf"}
        hidden
        onChange={uploadDocument}
      />

      {/* SIDEBAR */}
      <aside className="sidebar">

        <div className="brand">
          <div className="brand-logo"><Icon name="platform" size={19} /></div>

          <div>
            <h1>INDUSTRIAL AI</h1>
              <span>SOVEREIGN WORKBENCH</span>
          </div>
        </div>

        <div className="nav-title">PLATFORM</div>

        <nav>
          {navigation.map((item) => (
            <button
              key={item.label}
              className={activeNav === item.label ? "nav-item active" : "nav-item"}
              aria-current={activeNav === item.label ? "page" : undefined}
              onClick={() => {
                setActiveNav(item.label);
              }}
            >
              <span className="nav-icon"><Icon name={item.icon} size={17} /></span>
              {item.label}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">

          <div className="security-card">
            <div className="security-icon">⌑</div>

            <div>
              <strong>ON-PREMISE WORKSPACE</strong>
              <small>For confidential industrial work</small>
            </div>
          </div>

          <div className="system-card">
            <div className="system-header">
              <span className={`pulse-dot ${!healthChecked ? "status-checking" : backendOnline && ollamaOnline ? "status-available" : "status-offline"}`}></span>
              <strong>
                {!healthChecked
                  ? "CHECKING AVAILABILITY"
                  : !backendOnline
                  ? "BACKEND UNAVAILABLE"
                  : ollamaOnline
                  ? "BACKEND & AI AVAILABLE"
                  : "BACKEND AVAILABLE · AI UNAVAILABLE"}
              </strong>
            </div>

            <div className="system-row">
              <span>Backend service</span>
              <b>{!healthChecked ? "CHECKING" : backendOnline ? "AVAILABLE" : "UNAVAILABLE"}</b>
            </div>

            <div className="system-row">
              <span>AI service</span>
              <b>{!healthChecked ? "CHECKING" : ollamaOnline ? "AVAILABLE" : "UNAVAILABLE"}</b>
            </div>
          </div>

        </div>
      </aside>

      {/* MAIN */}
      <main
        className="main"
        data-view={activeNav.toLowerCase().replace(/\s+/g, "-")}
      >

        <section className="landing-page">
          <nav className="landing-nav" aria-label="Main navigation">
            <button className="landing-brand" onClick={() => setActiveNav("Platform")}>
              <span className="brand-logo"><Icon name="platform" size={18} /></span>
              <span>INDUSTRIAL AI <b>/ SOVEREIGN WORKBENCH</b></span>
            </button>
            <div className="landing-nav-links">
              <a href="#platform-capabilities">Platform</a>
              <a href="#platform-security">Security</a>
              <button className="landing-login" onClick={() => setActiveNav("Dashboard")}>
                {isAuthenticated ? `Open workspace (${user?.username})` : "Sign in / Open workspace"}{" "}
                <Icon name="arrow" size={14} />
              </button>
            </div>
          </nav>

          <section className="landing-hero">
            <img
              className="landing-hero-image"
              src="/images/refinery-hero.jpg"
              alt="A large industrial refinery with process towers and pipework"
            />
            <div className="landing-hero-content">
              <span className="eyebrow"><i /> SOVEREIGN INDUSTRIAL INTELLIGENCE</span>
              <h1>ENGINEERING<br />INTELLIGENCE.<br /><span>BUILT FOR THE<br />INDUSTRIAL WORLD.</span></h1>
              <p>
                Transform complex industrial knowledge, technical documentation
                and engineering drawings into actionable intelligence — within
                your organization&apos;s secure environment.
              </p>
              <div className="landing-actions">
                <a className="primary-btn" href="#platform-capabilities">
                  Explore the Platform <Icon name="arrow" size={15} />
                </a>
                <button className="secondary-btn" onClick={() => setActiveNav("Dashboard")}>
                  Enter Workspace <Icon name="arrow" size={15} />
                </button>
              </div>
              <div className="landing-proof">
                <span><i /> PRIVATE BY DESIGN</span>
                <span>ENGINEERING KNOWLEDGE</span>
                <span>SOURCE-LINKED ANSWERS</span>
              </div>
            </div>
            <div className="landing-hero-caption">
              <span>INDUSTRIAL OPERATIONS · REPRESENTATIVE FACILITY</span>
              <span>INDUSTRIAL AI WORKBENCH</span>
            </div>
          </section>

          <section className="landing-intro" id="platform-capabilities">
            <div>
              <span className="section-label">THE INDUSTRIAL AI PLATFORM</span>
              <h2>Built for work that<br />cannot leave your site.</h2>
            </div>
            <p>
              Bring operational knowledge, engineering documents and local
              intelligence together in one controlled environment—without
              sending sensitive data to the cloud.
            </p>
          </section>

          <section className="landing-capabilities-heading">
            <span className="section-label">PLATFORM CAPABILITIES</span>
            <h2>Purpose-built for industrial work.</h2>
          </section>

          <section className="landing-capabilities">
            <article className="capability-card capability-featured">
              <span className="capability-index">01 / INTELLIGENCE</span>
              <div className="capability-icon">✳</div>
              <h3>Specialized AI workflows</h3>
              <p>Purpose-built assistance brings relevant knowledge and analysis into the flow of industrial work.</p>
              <button onClick={() => setActiveNav("AI Workflows")}>Explore intelligent workflows <span>↗</span></button>
            </article>
            <article className="capability-card">
              <span className="capability-index">02 / KNOWLEDGE</span>
              <div className="capability-icon">◫</div>
              <h3>Industrial knowledge intelligence</h3>
              <p>Make operational procedures and technical documents discoverable, with evidence linked to its source.</p>
              <button onClick={() => setActiveNav("Documents")}>Open document intelligence <span>↗</span></button>
            </article>
            <article className="capability-card">
              <span className="capability-index">03 / ENGINEERING</span>
              <div className="capability-icon">⌁</div>
              <h3>Engineering drawing understanding</h3>
              <p>Explore drawing details and use visual analysis to support a clearer engineering review.</p>
              <button onClick={() => setActiveNav("Drawing Analysis")}>Analyze a drawing <span>↗</span></button>
            </article>
          </section>

          <section className="landing-knowledge">
            <div className="knowledge-visual" aria-hidden="true">
              <div className="knowledge-sheet knowledge-sheet-back" />
              <div className="knowledge-sheet knowledge-sheet-front">
                <span>INDUSTRIAL KNOWLEDGE</span>
                <i /><i /><i /><i />
                <b />
                <i /><i /><i />
              </div>
              <span className="visual-caption">DOCUMENT UNDERSTANDING · SOURCE REFERENCES</span>
            </div>
            <div className="knowledge-copy">
              <span className="capability-index">02 / INDUSTRIAL KNOWLEDGE INTELLIGENCE</span>
              <h2>Find the detail.<br /><span>See where it came from.</span></h2>
              <p>Make operating procedures and technical documents easier to explore. Answers can be traced to source passages and page references returned by your workspace.</p>
              <button className="editorial-link" onClick={() => setActiveNav("Documents")}>Explore document intelligence <span>↗</span></button>
            </div>
          </section>

          <section className="landing-drawing">
            <div className="drawing-story">
              <span className="capability-index">03 / ENGINEERING DRAWING UNDERSTANDING</span>
              <h2>Read the drawing.<br /><span>Keep the engineering in view.</span></h2>
              <p>Bring visual analysis into the engineering workflow while keeping the original drawing available for review and interpretation.</p>
              <button className="editorial-link" onClick={() => setActiveNav("Drawing Analysis")}>Open drawing analysis <span>↗</span></button>
            </div>
            <figure className="drawing-story-visual">
              <img src={drawingSample} alt="Representative industrial engineering drawing" />
              <figcaption><span>ENGINEERING DRAWING</span><span>ILLUSTRATIVE EXAMPLE</span></figcaption>
            </figure>
          </section>

          <section className="landing-workflow">
            <div className="workflow-editorial-heading">
              <span className="section-label">SPECIALIZED AI WORKFLOWS</span>
              <h2>From industrial question<br />to grounded response.</h2>
              <p>A focused sequence helps bring technical context and supporting evidence together for expert review.</p>
            </div>
            <div className="workflow-editorial-steps">
              <div><span>01</span><strong>Understand</strong><p>Clarify the request and its context.</p></div>
              <b>—</b>
              <div><span>02</span><strong>Find evidence</strong><p>Bring forward relevant knowledge and source references.</p></div>
              <b>—</b>
              <div><span>03</span><strong>Respond</strong><p>Present useful analysis with source context.</p></div>
            </div>
          </section>

          <section className="landing-security" id="platform-security">
            <div className="security-copy">
              <span className="section-label">CONFIDENTIAL WORK, ON YOUR TERMS</span>
              <h2>Your intelligence.<br /><span>Your infrastructure.</span></h2>
              <p>
                Keep industrial knowledge and analysis within your
                organization&apos;s environment, with clear source context
                to support expert review.
              </p>
              <button className="secondary-btn" onClick={() => setActiveNav("Dashboard")}>
                Enter secure workspace <Icon name="arrow" size={15} />
              </button>
            </div>
            <div className="security-principles">
              <div>
                <span className="security-principle-icon"><Icon name="shield" size={19} /></span>
                <span><strong>Private by design</strong><small>Work within your organization&apos;s environment.</small></span>
              </div>
              <div>
                <span className="security-principle-icon"><Icon name="documents" size={19} /></span>
                <span><strong>Evidence in view</strong><small>Return to the source behind a response.</small></span>
              </div>
              <div>
                <span className="security-principle-icon"><Icon name="workflows" size={19} /></span>
                <span><strong>Expert-led decisions</strong><small>Use analysis as context for informed review.</small></span>
              </div>
            </div>
          </section>

          <footer className="landing-footer">
            <span>INDUSTRIAL AI WORKBENCH</span>
            <span>SOVEREIGN BY DESIGN. BUILT FOR INDUSTRY.</span>
            <button onClick={() => setActiveNav("Dashboard")}>Launch workspace ↗</button>
          </footer>
        </section>

        {/* TOP BAR */}
        <header className="topbar">

          <div>
            <div className="breadcrumb">
              WORKSPACE <span>/</span> {effectiveNav.toUpperCase()}
            </div>

            <h2>{{
              Platform: "Platform overview",
              Dashboard: "Operations overview",
              Documents: "Document intelligence",
              "Drawing Analysis": "Drawing analysis",
              "AI Workflows": "Intelligent workflows",
              "AI Workspace": "AI workspace",
              "Document Access": "Document access & ACLs",
              "User Management": "User & role administration",
              "Employee Activity": "Employee activity monitoring",
              "Audit Logs": "Security audit logs",
            }[effectiveNav]}</h2>

            <p>
              Private intelligence for confidential industrial operations
            </p>
          </div>

          <div className="top-actions">

            <div className="connection">
              <span className={`green-dot ${healthChecked && !(backendOnline && ollamaOnline) ? "status-offline" : ""}`}></span>
              {!healthChecked
                ? "CHECKING AVAILABILITY"
                : !backendOnline
                ? "BACKEND UNAVAILABLE"
                : ollamaOnline
                ? "BACKEND & AI AVAILABLE"
                : "BACKEND AVAILABLE · AI UNAVAILABLE"}
            </div>

            <div className="model-chip">
              <span>◉</span>
              PRIVATE AI
              <small>ON-PREMISE</small>
            </div>

            {isAuthenticated && user && (
              <>
                <div className="user-chip">
                  <span>{user.username}</span>
                  <span className="role-badge">{user.role}</span>
                </div>
                <button type="button" className="logout-btn" onClick={handleLogout}>
                  Sign out
                </button>
              </>
            )}

          </div>

        </header>

        {/* HERO */}
        <section className="hero">

          <div className="dashboard-hero-copy">
            <div className="hero-label">
              <span></span>
              YOUR PRIVATE INDUSTRIAL WORKSPACE
            </div>

            <h1>
              Bring the right knowledge
              <br />
              <span>to the work ahead.</span>
            </h1>

            <p>
              Continue with a document, examine an engineering drawing, or
              ask a question grounded in the knowledge available here.
            </p>

            <div className="hero-buttons">

              <button
                className="primary-btn"
                onClick={() => setActiveNav("Drawing Analysis")}
              >
                <Icon name="drawing" size={17} />
                Review a drawing
              </button>

              <button
                className="secondary-btn"
                onClick={() => setActiveNav("AI Workspace")}
              >
                Open AI workspace <Icon name="arrow" size={15} />
              </button>

            </div>
          </div>

        </section>

        {activeNav === "Dashboard" && (
          <section className="dashboard-overview">
            <div className="dashboard-primary">
              <span className="section-label">A PRACTICAL NEXT STEP · {user?.role?.toUpperCase()}</span>
              <h3>Choose what needs your attention.</h3>
              <p>Bring a technical document, drawing or operational question into your private workspace.</p>
              <div className="dashboard-actions">
                <button className="dashboard-action" onClick={() => setActiveNav("Documents")}>
                  <span className="action-number">01</span>
                  <span>
                    <strong>{canUpload ? "Explore or upload a document" : "Explore authorized documents"}</strong>
                    <small>{canUpload ? "Upload a PDF or technical text" : "Review approved operating procedures"}</small>
                  </span>
                  <b>↗</b>
                </button>
                <button className="dashboard-action" onClick={() => setActiveNav("Drawing Analysis")}>
                  <span className="action-number">02</span>
                  <span>
                    <strong>Review an engineering drawing</strong>
                    <small>{canUpload ? "Upload or inspect a drawing file" : "View authorized engineering drawings"}</small>
                  </span>
                  <b>↗</b>
                </button>
                <button className="dashboard-action" onClick={() => setActiveNav("AI Workspace")}>
                  <span className="action-number">03</span>
                  <span><strong>Ask a technical question</strong><small>Search the knowledge available to this workspace</small></span>
                  <b>↗</b>
                </button>
                <button className="dashboard-action" onClick={() => setActiveNav("Document Access")}>
                  <span className="action-number">04</span>
                  <span>
                    <strong>Manage authorized records</strong>
                    <small>{authorizedDocuments.length} accessible documents in your scope</small>
                  </span>
                  <b>↗</b>
                </button>
                {canViewUsers && (
                  <button className="dashboard-action" onClick={() => setActiveNav("Employee Activity")}>
                    <span className="action-number">05</span>
                    <span><strong>Monitor employee activity</strong><small>View active sessions, login/logout history, and status</small></span>
                    <b>↗</b>
                  </button>
                )}
                {canViewAudit && (
                  <button className="dashboard-action" onClick={() => setActiveNav("Audit Logs")}>
                    <span className="action-number">{canViewUsers ? "06" : "05"}</span>
                    <span><strong>Review audit trail</strong><small>Inspect hash-chained local access events</small></span>
                    <b>↗</b>
                  </button>
                )}
              </div>
            </div>

            <div className="dashboard-secondary">
              <section className="workspace-summary">
                <div className="summary-heading">
                  <span className="section-label">CURRENT DOCUMENT</span>
                  <button type="button" onClick={() => setActiveNav("Document Access")}>Switch document ↗</button>
                </div>
                {fileName ? (
                  <div className="summary-file">
                    <span className="file-mark">FILE</span>
                    <div>
                      <strong>{visibleFileLabel}</strong>
                      <small>{uploadStatus || "Available in this workspace"}</small>
                      {documentReport && (
                        <small>
                          {documentReport.pages ?? 0} pages
                          {typeof documentReport.processing_time_seconds === "number"
                            ? ` · Processed in ${documentReport.processing_time_seconds.toFixed(2)}s`
                            : ""}
                        </small>
                      )}
                    </div>
                  </div>
                ) : (
                  <p className="empty-note">No document has been selected for this workspace yet.</p>
                )}
              </section>

              <section className="workspace-summary">
                <div className="summary-heading">
                  <span className="section-label">AUTHORIZED ACTIVITY</span>
                  <button type="button" onClick={() => setActiveNav("Document Access")}>View all ↗</button>
                </div>
                {recentDocuments.length > 0 ? (
                  <div className="recent-document-list">
                    {recentDocuments.slice(0, 3).map((document, index) => (
                      <div className="recent-document" key={`${document.filename}-${index}`}>
                        <span className="file-mark">FILE</span>
                        <div>
                          <strong>{document.displayName || document.filename}</strong>
                          <small>
                            {document.status}
                            {typeof document.pages === "number" ? ` · ${document.pages} pages` : ""}
                          </small>
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="empty-note">Authorized documents in your workspace will appear here.</p>
                )}
              </section>

              <section className="workspace-summary">
                <div className="summary-heading">
                  <span className="section-label">RECENT AI-ASSISTED WORK</span>
                  <button type="button" onClick={() => setActiveNav("AI Workspace")}>Open workspace ↗</button>
                </div>
                {chatHistory.length > 0 ? (
                  <button
                    type="button"
                    className="recent-question"
                    onClick={() => {
                      setQuestion(chatHistory[0].question);
                      setAnswer(chatHistory[0].answer);
                      setAnswerSources(chatHistory[0].sources);
                      setActiveNav("AI Workspace");
                    }}
                  >
                    <span>“{chatHistory[0].question}”</span>
                    <small>{excerptText(chatHistory[0].answer, 160)}</small>
                  </button>
                ) : (
                  <p className="empty-note">Questions and source-grounded responses will appear here after your first session.</p>
                )}
              </section>

              <section className="availability-panel">
                <div className="summary-heading">
                  <span className="section-label">WORKSPACE AVAILABILITY</span>
                  <span className={`availability-state ${!healthChecked ? "checking" : backendOnline && ollamaOnline ? "available" : "unavailable"}`}>
                    {!healthChecked ? "CHECKING" : backendOnline && ollamaOnline ? "AVAILABLE" : backendOnline ? "DEGRADED" : "UNAVAILABLE"}
                  </span>
                </div>
                <div className="availability-row">
                  <span>Backend service</span>
                  <b>{!healthChecked ? "Checking" : backendOnline ? "Available" : "Unavailable"}</b>
                </div>
                <div className="availability-row">
                  <span>AI text &amp; drawing analysis</span>
                  <b>{!healthChecked ? "Checking" : ollamaOnline ? "Available" : "Unavailable"}</b>
                </div>
                <div className="availability-row">
                  <span>Current activity</span>
                  <b>
                    {loading
                      ? "In progress"
                      : uploadFailed
                      ? "Needs attention"
                      : fileName
                      ? "Ready"
                      : "No active task"}
                  </b>
                </div>
                {canViewDiagnostics && healthDiagnostics && (
                  <div className="diagnostics-grid">
                    <div className="diagnostics-cell">
                      <span>TEXT MODEL</span>
                      <strong>{healthDiagnostics.model || "—"}</strong>
                    </div>
                    <div className="diagnostics-cell">
                      <span>VISION MODEL</span>
                      <strong>{healthDiagnostics.vision_model || "—"}</strong>
                    </div>
                    <div className="diagnostics-cell">
                      <span>INDEXED CHUNKS</span>
                      <strong>{healthDiagnostics.indexed_chunks_total ?? 0}</strong>
                    </div>
                  </div>
                )}
              </section>
            </div>
          </section>
        )}

        {(activeNav === "Documents" || activeNav === "Drawing Analysis") && (
          <section className={`workspace-grid tool-workspace ${activeNav === "Drawing Analysis" ? "drawing-workspace" : "document-workspace"}`}>
            <div className="panel drawing-panel">
              <div className="panel-header">
                <div>
                  <span className="section-label">{activeNav === "Documents" ? "DOCUMENT INTELLIGENCE" : "ENGINEERING INTELLIGENCE"}</span>
                  <h3>{activeNav === "Documents" ? (canUpload ? "Add to your industrial knowledge" : "Explore authorized documents") : (canUpload ? "Analyze an engineering drawing" : "Inspect authorized drawings")}</h3>
                </div>
                {loading && <span className="live-badge">PROCESSING</span>}
              </div>

              <p className="tool-description">
                {activeNav === "Documents"
                  ? "Bring operating procedures, maintenance records and technical references into a searchable workspace."
                  : "Review an engineering image with private visual analysis and keep the original drawing in view."}
              </p>

              {canUpload ? (
                <>
                  <div className="upload-visibility-row">
                    <span>Document visibility level</span>
                    <select
                      aria-label="Document visibility level"
                      className="rbac-select"
                      value={uploadVisibility}
                      onChange={(e) => setUploadVisibility(e.target.value)}
                    >
                      <option value="private">Private (Owner only)</option>
                      <option value="department">Department ({user?.department || "Assigned dept"})</option>
                      <option value="organization">Organization (All roles)</option>
                    </select>
                  </div>

                  <div
                    className="upload-zone"
                    onClick={() => document.getElementById("fileInput").click()}
                    onDragOver={(event) => event.preventDefault()}
                    onDrop={(event) => {
                      event.preventDefault();
                      const file = event.dataTransfer.files?.[0];
                      if (!file) return;
                      const input = document.getElementById("fileInput");
                      const transfer = new DataTransfer();
                      transfer.items.add(file);
                      input.files = transfer.files;
                      uploadDocument({ target: input });
                    }}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        document.getElementById("fileInput").click();
                      }
                    }}
                  >
                    <div className="upload-symbol">{activeNav === "Documents" ? "◫" : "⌁"}</div>
                    <h4>{activeNav === "Documents" ? "Drop a document to begin" : "Drop an engineering drawing to begin"}</h4>
                    <p>{activeNav === "Documents" ? "PDF OR TXT · SELECT OR DRAG A FILE" : "JPG · PNG · WEBP · PDF"}</p>
                    <button type="button" className="upload-btn">Choose a file</button>
                  </div>
                </>
              ) : (
                <div className="readonly-notice">
                  <strong>Read-Only Role ({user?.role}):</strong> Document uploads are restricted to
                  Engineers and Administrators. Select an authorized record from{" "}
                  <button type="button" className="text-btn" onClick={() => setActiveNav("Document Access")}>
                    Document Access
                  </button>{" "}
                  to inspect pages or query Industrial AI.
                </div>
              )}

              {fileName && (
                <div className="file-info">
                  <span className="file-mark">FILE</span>
                  <div>
                    <strong>{visibleFileLabel}</strong>
                    <small>{uploadStatus}</small>
                  </div>
                  {loading ? <span className="spinner" /> : uploadFailed ? <span className="failure-mark">!</span> : <span className="success-check">✓</span>}
                </div>
              )}

              {activeNav === "Drawing Analysis" && previewImageDataUrl && (
                <figure className="drawing-preview">
                  <div className="drawing-preview-toolbar">
                    <span>ORIGINAL DRAWING</span>
                    <div className="zoom-controls">
                      <button type="button" onClick={() => setDrawingZoom((zoom) => Math.max(0.5, zoom - 0.25))}>−</button>
                      <span>{Math.round(drawingZoom * 100)}%</span>
                      <button type="button" onClick={() => setDrawingZoom((zoom) => Math.min(2.5, zoom + 0.25))}>＋</button>
                      <button type="button" onClick={() => setDrawingZoom(1)}>Reset</button>
                    </div>
                  </div>
                  <div className="drawing-preview-viewport">
                    <img
                      src={previewImageDataUrl}
                      alt={`Preview of ${visibleFileLabel}`}
                      style={{ transform: `scale(${drawingZoom})` }}
                    />
                  </div>
                  <figcaption>{visibleFileLabel}</figcaption>
                </figure>
              )}
              {activeNav === "Drawing Analysis" && fileName.toLowerCase().endsWith(".pdf") && !previewImageDataUrl && (
                <button
                  type="button"
                  className="text-btn drawing-page-button"
                  onClick={() => openSourcePage({ source: fileName, page: 1, document_type: "pdf" })}
                >
                  Inspect first PDF page ↗
                </button>
              )}
            </div>

            <aside className="tool-aside">
              <div className="aside-heading">
                <span className="section-label">{activeNav === "Documents" ? "WORKSPACE DOCUMENT" : "ANALYSIS SESSION"}</span>
              </div>
              {fileName ? (
                <>
                  <p className="aside-file-name">{visibleFileLabel}</p>
                  <p className="empty-note">{uploadStatus || "This file is selected for your current workspace."}</p>
                  {documentReport && (
                    <div className="document-facts">
                      <div><span>Pages</span><strong>{documentReport.pages ?? "—"}</strong></div>
                      <div>
                        <span>Processing time</span>
                        <strong>
                          {typeof documentReport.processing_time_seconds === "number"
                            ? `${documentReport.processing_time_seconds.toFixed(2)}s`
                            : "Available after processing"}
                        </strong>
                      </div>
                    </div>
                  )}
                  {canUpload && activeNav === "Drawing Analysis" && (
                    <button className="aside-link" onClick={() => document.getElementById("fileInput").click()}>
                      Replace drawing ↗
                    </button>
                  )}
                  {activeNav === "Documents" && fileName.toLowerCase().endsWith(".pdf") && (
                    <button
                      className="aside-link"
                      onClick={() => openSourcePage({ source: fileName, page: 1, document_type: "pdf" })}
                    >
                      Preview first page ↗
                    </button>
                  )}
                  <button className="aside-link" onClick={() => setActiveNav("AI Workspace")}>
                    Ask about this {activeNav === "Documents" ? "document" : "drawing"} ↗
                  </button>
                </>
              ) : (
                <p className="empty-note">
                  {activeNav === "Documents"
                    ? "The document you select or upload will appear here with searchable source references."
                    : "Select or upload a drawing to open its preview and analysis results in this workspace."}
                </p>
              )}
              {activeNav === "Documents" && (
                <div className="aside-recent-documents">
                  <div className="summary-heading">
                    <span className="section-label">RECENT IN THIS SESSION</span>
                  </div>
                  {recentDocuments.length > 0 ? (
                    recentDocuments.map((document, index) => (
                      <div className="aside-recent-document" key={`${document.filename}-${index}`}>
                        <strong>{document.displayName || document.filename}</strong>
                        <small>
                          {document.status}
                          {typeof document.pages === "number" ? ` · ${document.pages} pages` : ""}
                        </small>
                      </div>
                    ))
                  ) : (
                    <p className="empty-note">Processed documents will appear here.</p>
                  )}
                </div>
              )}
            </aside>
          </section>
        )}

        {activeNav === "Document Access" && (
          <DocumentAccessPanel
            documents={authorizedDocuments}
            selectedSource={fileName}
            onSelectSource={handleSelectAuthorizedDocument}
            onRefreshDocuments={loadAuthorizedDocuments}
          />
        )}

        {activeNav === "User Management" && canViewUsers && <UserManagementPanel />}

        {activeNav === "Employee Activity" && canViewUsers && <EmployeeActivityPanel />}

        {activeNav === "Audit Logs" && canViewAudit && <AuditLogsPanel />}

        {activeNav === "AI Workflows" && (
          <section className="workflow-page">
            <div className="workflow-intro">
              <span className="section-label">SPECIALIZED AI WORKFLOWS</span>
              <h3>One workspace for complex industrial questions.</h3>
              <p>Bring a document or question into one focused workflow. Find relevant evidence and receive a response with source references when available.</p>
              <button className="primary-btn" onClick={() => setActiveNav("AI Workspace")}>Start a technical inquiry ↗</button>
            </div>
            <div className="workflow-steps">
              <div><span>01</span><strong>Understand the task</strong><p>Interpret the industrial request in its working context.</p></div>
              <div><span>02</span><strong>Find relevant evidence</strong><p>Search available documents and preserve source references.</p></div>
              <div><span>03</span><strong>Analyze and respond</strong><p>Present a clear answer or drawing analysis for expert review.</p></div>
            </div>
          </section>
        )}

        {/* ANALYSIS RESULT */}
        {(answer || uploadStatus) &&
          effectiveNav !== "Document Access" &&
          effectiveNav !== "User Management" &&
          effectiveNav !== "Employee Activity" &&
          effectiveNav !== "Audit Logs" && (
          <section className="result-panel">

            <div className="result-header">

              <div>
                <span className="section-label">03 / OUTPUT</span>
                <h3>AI Analysis Result</h3>
              </div>

              <div className="result-status">
                {loading ? "IN PROGRESS" : uploadStatus ? "DOCUMENT STATUS" : "RESPONSE"}
              </div>

            </div>

            {uploadStatus && (
              <div className="status-message">
                {loading ? "◌" : "✓"} {uploadStatus}
              </div>
            )}

            {documentReport && (
              <div className="extraction-report">
                <div className="extraction-stats">
                  <div>
                    <span>Filename</span>
                    <strong>{documentReport.displayName || documentReport.filename}</strong>
                  </div>
                  <div>
                    <span>PDF pages</span>
                    <strong>{documentReport.pages ?? 0}</strong>
                  </div>
                  <div>
                    <span>Document status</span>
                    <strong>{documentReport.cache_hit ? "Previously processed" : "Processed on upload"}</strong>
                  </div>
                  <div>
                    <span>Processing time</span>
                    <strong>
                      {typeof documentReport.processing_time_seconds === "number"
                        ? `${documentReport.processing_time_seconds.toFixed(2)}s`
                        : "Not available"}
                    </strong>
                  </div>
                </div>

                <h4>Document text by page</h4>
                {(documentReport.page_texts || []).length === 0 ? (
                  <p className="empty-note">No extracted page text was returned for this file.</p>
                ) : (
                  (documentReport.page_texts || []).map((page) => (
                    <article className="page-group" key={`page-${page.page}`}>
                      <header>
                        <strong>{formatPageLabel(page.page)}</strong>
                      </header>
                      <pre>{page.text}</pre>
                    </article>
                  ))
                )}

                <div className="chunk-explorer">
                  <div className="chunk-explorer-header">
                    <h4>Search document evidence</h4>
                    <span>
                      {filteredChunks.length} matching passages
                    </span>
                  </div>
                  <input
                    className="chunk-search"
                    value={chunkQuery}
                    onChange={(event) => {
                      setChunkQuery(event.target.value);
                      setChunkPage(1);
                    }}
                    placeholder="Search extracted text or page number"
                  />
                  {visibleChunks.length === 0 ? (
                    <p className="empty-note">No passages match that search.</p>
                  ) : (
                    visibleChunks.map((chunk) => {
                      const expanded = Boolean(expandedChunks[chunk.chunk_id]);
                      const fullText = chunk.text || "";
                      const preview = fullText.length > 180 ? `${fullText.slice(0, 180)}...` : fullText;
                      const canViewPage =
                        Number.isInteger(Number(chunk.page)) &&
                        Number(chunk.page) > 0 &&
                        (chunk.document_type === "pdf" || !chunk.document_type);
                      return (
                        <article className="chunk-card" key={chunk.chunk_id || preview}>
                          <header>
                            <div>
                              <strong>{formatPageLabel(chunk.page)}</strong>
                              <small>Source passage</small>
                            </div>
                            <button
                              type="button"
                              className="text-btn"
                              onClick={() =>
                                setExpandedChunks((current) => ({
                                  ...current,
                                  [chunk.chunk_id]: !current[chunk.chunk_id],
                                }))
                              }
                            >
                              {expanded ? "Collapse" : "Expand"}
                            </button>
                          </header>
                          <pre>{expanded ? fullText : preview}</pre>
                          {canViewPage && (
                            <button
                              type="button"
                              className="text-btn"
                              onClick={() => openSourcePage(chunk)}
                            >
                              View {formatPageLabel(chunk.page)}
                            </button>
                          )}
                        </article>
                      );
                    })
                  )}
                  {filteredChunks.length > CHUNK_PAGE_SIZE && (
                    <div className="chunk-pager">
                      <button
                        type="button"
                        className="text-btn"
                        onClick={() => setChunkPage((page) => Math.max(1, page - 1))}
                        disabled={safeChunkPage <= 1}
                      >
                        Previous
                      </button>
                      <span>
                        Page {safeChunkPage} of {chunkPageCount}
                      </span>
                      <button
                        type="button"
                        className="text-btn"
                        onClick={() =>
                          setChunkPage((page) => Math.min(chunkPageCount, page + 1))
                        }
                        disabled={safeChunkPage >= chunkPageCount}
                      >
                        Next
                      </button>
                    </div>
                  )}
                </div>
              </div>
            )}

            {answer && (
              <div className="markdown-result">
                <ReactMarkdown>
                  {answer}
                </ReactMarkdown>
              </div>
            )}

            {answerSources.length > 0 && (
              <div className="source-evidence">
                <h4>Supporting source evidence</h4>
                <p className="empty-note">
                  Page numbers below come from the retrieved document records.
                </p>
                {answerSources.map((source, index) => {
                  const canViewPage =
                    source.document_type === "pdf" &&
                    Number.isInteger(Number(source.page)) &&
                    Number(source.page) > 0;
                  return (
                    <article
                      className="source-card"
                      key={`${source.chunk_id || "source"}-${index}`}
                    >
                      <header>
                        <strong>{source.display_name || source.source || "Uploaded document"}</strong>
                        <span>{formatPageLabel(source.page)}</span>
                      </header>
                      <pre>{source.text || "No evidence text was returned for this reference."}</pre>
                      {canViewPage && (
                        <button
                          type="button"
                          className="text-btn"
                          onClick={() => openSourcePage(source)}
                        >
                          View {formatPageLabel(source.page)}
                        </button>
                      )}
                    </article>
                  );
                })}
              </div>
            )}

            {answer && (
              <button
                className="primary-btn"
                onClick={() => generatePDF(answer)}
                style={{ marginTop: "15px" }}
              >
                📄 Download Analysis Report
              </button>
            )}

          </section>
        )}

        {pageViewer && (
          <div className="page-viewer" role="dialog" aria-modal="true">
            <div className="page-viewer-card">
              <header>
                <div>
                  <strong>
                    {pageViewer.filename} · {formatPageLabel(pageViewer.page)}
                  </strong>
                  <small>
                    {pageViewer.loading
                      ? "Opening the original PDF page..."
                      : pageViewer.highlight === "hit"
                      ? "Matching text is highlighted on this page."
                      : "Highlighting was not available. This is still the original PDF page."}
                  </small>
                </div>
                <div className="viewer-actions">
                  {pageViewer.imageUrl && (
                    <div className="zoom-controls">
                      <button type="button" onClick={() => setPageViewerZoom((zoom) => Math.max(0.5, zoom - 0.25))}>−</button>
                      <span>{Math.round(pageViewerZoom * 100)}%</span>
                      <button type="button" onClick={() => setPageViewerZoom((zoom) => Math.min(2.5, zoom + 0.25))}>＋</button>
                      <button type="button" onClick={() => setPageViewerZoom(1)}>Reset</button>
                    </div>
                  )}
                  <button type="button" className="text-btn" onClick={closePageViewer}>
                    Close
                  </button>
                </div>
              </header>
              {pageViewer.error && <p className="empty-note">{pageViewer.error}</p>}
              {pageViewer.imageUrl && (
                <img
                  src={pageViewer.imageUrl}
                  alt={`${pageViewer.filename} PDF page ${pageViewer.page}`}
                  style={{ transform: `scale(${pageViewerZoom})` }}
                />
              )}
            </div>
          </div>
        )}

        {/* CHAT */}
        {effectiveNav !== "Document Access" &&
          effectiveNav !== "User Management" &&
          effectiveNav !== "Employee Activity" &&
          effectiveNav !== "Audit Logs" && (
        <section className="chat-panel" id="chat-section">

          <div className="chat-header">

            <div>
              <span className="section-label">04 / ASSISTANT</span>
              <h3>Ask Industrial AI</h3>
              <p>
                {searchScope === "single" && fileName
                  ? `Searching only selected document: ${visibleFileLabel}`
                  : `Searching across all ${authorizedDocuments.length} authorized industrial documents.`}
              </p>
            </div>

            <div className="chat-header-controls">
              <select
                aria-label="Search scope"
                className="chat-scope-select"
                value={searchScope === "single" && fileName ? "single" : "all"}
                onChange={(e) => setSearchScope(e.target.value)}
              >
                <option value="all">
                  All Authorized Documents ({authorizedDocuments.length})
                </option>
                {fileName && (
                  <option value="single">
                    Only Selected: {visibleFileLabel}
                  </option>
                )}
              </select>
              <div className="chat-model">
                ◉ PRIVATE AI · ON-PREMISE
              </div>
            </div>

          </div>

          {activeNav === "AI Workspace" && (
            <div className="conversation-layout">
              <aside className="chat-history-sidebar">
                <div className="history-heading">
                  <span className="section-label">RECENT QUESTIONS</span>
                  <span>{chatHistory.length}</span>
                </div>
                {chatHistory.length === 0 ? (
                  <p className="empty-note">Your recent questions will appear here.</p>
                ) : (
                  chatHistory.map((item, index) => (
                    <button
                      type="button"
                      className="history-item"
                      key={`${item.question}-${index}`}
                      onClick={() => {
                        setQuestion(item.question);
                        setAnswer(item.answer);
                        setAnswerSources(item.sources);
                      }}
                    >
                      <span>◌</span>
                      <span>{item.question}</span>
                    </button>
                  ))
                )}
              </aside>

              <div className="conversation-content" aria-live="polite">
                {chatHistory.length === 0 && !loading ? (
                  <div className="conversation-empty">
                    <span className="conversation-mark">◉</span>
                    <h4>Ask your industrial knowledge base</h4>
                    <p>Responses search all authorized company documents automatically.</p>
                  </div>
                ) : (
                  [...chatHistory].reverse().map((item, index) => (
                    <article className="conversation-turn" key={`${item.question}-${index}`}>
                      <div className="user-message"><span>YOU</span><p>{item.question}</p></div>
                      <div className="assistant-message">
                        <span className="assistant-label">INDUSTRIAL AI <i>PRIVATE</i></span>
                        <ReactMarkdown>{item.answer}</ReactMarkdown>
                      </div>
                    </article>
                  ))
                )}
                {loading && answer && (
                  <article className="conversation-turn">
                    <div className="user-message"><span>YOU</span><p>{question}</p></div>
                    <div className="assistant-message">
                      <span className="assistant-label">INDUSTRIAL AI <i>STREAMING</i></span>
                      <ReactMarkdown>{answer}</ReactMarkdown>
                    </div>
                  </article>
                )}
                {loading && (
                  <div className="processing-indicator">
                    <span className="spinner" />
                    Finding supporting evidence and preparing a response…
                  </div>
                )}
              </div>

              <aside className="retrieved-context">
                <div className="context-heading">
                  <span className="section-label">RETRIEVED CONTEXT</span>
                  <strong>{answerSources.length} SOURCES</strong>
                </div>
                {answerSources.length === 0 ? (
                  <p className="empty-note">Source references will appear with the answer.</p>
                ) : (
                  answerSources.map((source, index) => (
                    <article className="context-source" key={`${source.chunk_id || "source"}-${index}`}>
                      <span>REF {String(index + 1).padStart(2, "0")}</span>
                      <strong>{source.display_name || source.source || "Indexed document"}</strong>
                      <small>{formatPageLabel(source.page)}</small>
                      <p>{excerptText(source.text, 150)}</p>
                      {source.document_type === "pdf" && (
                        <button type="button" onClick={() => openSourcePage(source)}>
                          Open source page ↗
                        </button>
                      )}
                    </article>
                  ))
                )}
              </aside>
            </div>
          )}

          {activeNav === "AI Workspace" && answer && (
            <button
              type="button"
              className="text-btn conversation-export"
              onClick={() => generatePDF(answer)}
            >
              Download analysis report ↗
            </button>
          )}

          <div className="chat-input-area">

            <textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask something about machine maintenance, safety, drawings..."
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  askAI();
                }
              }}
            />

            <button
              className="send-btn"
              onClick={askAI}
              disabled={loading}
            >
              {loading ? "Processing..." : "Send Query  →"}
            </button>

          </div>

          <div className="suggestions">

            <button
              onClick={() =>
                setQuestion(
                  "What should I do if machine vibration exceeds the normal limit?"
                )
              }
            >
              Machine vibration
            </button>

            <button
              onClick={() =>
                setQuestion(
                  "What safety precautions should I follow before maintenance?"
                )
              }
            >
              Safety precautions
            </button>

            <button
              onClick={() =>
                setQuestion(
                  "What preventive maintenance activities are required?"
                )
              }
            >
              Preventive maintenance
            </button>

          </div>

        </section>
          )}

        {/* FOOTER */}
        <footer>
          <span>INDUSTRIAL AI WORKBENCH</span>
          <span>PRIVATE • ON-PREMISE • INDUSTRIAL</span>
          <span>© 2026</span>
        </footer>

      </main>
    </div>
  );
}

export default App;
