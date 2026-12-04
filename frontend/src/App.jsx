import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import drawingSample from "../../images/machine1.jpeg";
import "./App.css";

const API = "http://127.0.0.1:5000";
const CHUNK_PAGE_SIZE = 5;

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
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [structuredAnalysis, setStructuredAnalysis] = useState(null);
  const [previewImageDataUrl, setPreviewImageDataUrl] = useState("");
  const [drawingZoom, setDrawingZoom] = useState(1);
  const [uploadStatus, setUploadStatus] = useState("");
  const [fileName, setFileName] = useState("");
  const [loading, setLoading] = useState(false);
  const [activeNav, setActiveNav] = useState("Platform");
  const [backendOnline, setBackendOnline] = useState(false);
  const [ollamaOnline, setOllamaOnline] = useState(false);
  const [healthChecked, setHealthChecked] = useState(false);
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

  const readFileAsDataUrl = (file) =>
    new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
      reader.onerror = () => resolve("");
      reader.readAsDataURL(file);
    });

  const loadImageForPdf = async (srcUrl) => {
    if (!srcUrl) return null;
    try {
      const img = new Image();
      img.crossOrigin = "anonymous";
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = reject;
        img.src = srcUrl;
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
        `Sovereign On-Premise AI Workbench  |  File: ${fileName || "Document"}  |  Generated: ${new Date().toLocaleString()}`,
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
      const textVal = String(value || "").trim();
      if (!textVal) return;
      doc.setFont("helvetica", "bold");
      doc.setFontSize(9.5);
      const labelText = `${label}: `;
      const labelW = Math.min(54, doc.getTextWidth(labelText) + 2);
      const wrapped = doc.splitTextToSize(textVal, contentW - labelW - 2);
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
        const wrapped = doc.splitTextToSize(String(item), contentW - 7);
        addPageIfNeeded(wrapped.length * 4.8 + 1.5);
        doc.text("•", margin + 2, y);
        doc.text(wrapped, margin + 6, y);
        y += wrapped.length * 4.8 + 1.5;
      });
    };

    const drawTable = (headers, rows, colWidths) => {
      if (!rows.length) return;
      const rowPad = 2;
      const lineH = 4.4;

      const drawHeaderRow = () => {
        addPageIfNeeded(12);
        doc.setFillColor(23, 33, 43);
        doc.rect(margin, y - 4, contentW, 6.5, "F");
        doc.setFont("helvetica", "bold");
        doc.setFontSize(8.8);
        doc.setTextColor(255, 255, 255);
        let x = margin + 2;
        headers.forEach((h, i) => {
          doc.text(String(h), x, y);
          x += colWidths[i];
        });
        doc.setTextColor(31, 41, 55);
        y += 5;
      };

      drawHeaderRow();
      doc.setFont("helvetica", "normal");
      doc.setFontSize(8.8);

      rows.forEach((row, rIdx) => {
        const cellLines = row.map((cell, i) =>
          doc.splitTextToSize(String(cell ?? ""), colWidths[i] - 3)
        );
        const maxLines = Math.max(1, ...cellLines.map((l) => l.length));
        const rowH = maxLines * lineH + rowPad * 2;
        if (y + rowH > pageHeight - 16) {
          doc.addPage();
          y = 18;
          drawHeaderRow();
          doc.setFont("helvetica", "normal");
          doc.setFontSize(8.8);
        }
        if (rIdx % 2 === 1) {
          doc.setFillColor(248, 250, 252);
          doc.rect(margin, y - 3.5, contentW, rowH, "F");
        }
        doc.setDrawColor(215, 222, 230);
        doc.rect(margin, y - 3.5, contentW, rowH, "S");
        let x = margin + 2;
        cellLines.forEach((lines, i) => {
          doc.text(lines, x, y + 0.5);
          x += colWidths[i];
        });
        y += rowH;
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
      doc.splitTextToSize(findingText, contentW).forEach((line) => {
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
            `${index + 1}. ${source.source || info.filename || "Uploaded document"}`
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
        line = line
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

        const bulletMatch = line.match(/^[-•*]\s*(.+)$/);
        if (bulletMatch) {
          const wrapped = doc.splitTextToSize(bulletMatch[1], contentW - 8);
          addPageIfNeeded(wrapped.length * 5 + 2);
          doc.text("•", margin, y);
          doc.text(wrapped, margin + 6, y);
          y += wrapped.length * 5 + 2;
          return;
        }

        const wrapped = doc.splitTextToSize(line, contentW);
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
        `Generated by Sovereign On-Premise Agentic AI Workbench  |  Page ${p} of ${totalPages}`,
        pageWidth / 2,
        pageHeight - 8,
        { align: "center" }
      );
    }

    doc.save("Industrial_AI_Analysis_Report.pdf");
  };

  useEffect(() => {
    let active = true;
    const checkHealth = async () => {
      try {
        const res = await fetch(`${API}/health`);
        const data = await res.json();
        if (!active) return;
        setBackendOnline(res.ok);
        setOllamaOnline(Boolean(data.ollama_reachable));
        setHealthChecked(true);
        if (data.active_document) {
          setFileName((prev) => prev || data.active_document);
          setUploadStatus((prev) => prev || "Active document loaded");
          setRecentDocuments((documents) =>
            documents.some((document) => document.filename === data.active_document)
              ? documents
              : [{ filename: data.active_document, status: "Available in workspace" }, ...documents]
          );
        }
      } catch {
        if (!active) return;
        setBackendOnline(false);
        setOllamaOnline(false);
        setHealthChecked(true);
      }
    };
    checkHealth();
    return () => {
      active = false;
    };
  }, []);

  const parseApiResponse = async (response) => {
    const text = await response.text();
    try {
      return text ? JSON.parse(text) : {};
    } catch {
      return { error: text || `HTTP ${response.status}` };
    }
  };

  const askAI = async () => {
    if (!question.trim()) return;

    const submittedQuestion = question.trim();
    setLoading(true);
    setAnswer("");
    setAiFindings("");
    setAnswerSources([]);
    setStructuredAnalysis(null);

    try {
      const response = await fetch(`${API}/ask`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ question: submittedQuestion }),
      });

      const data = await parseApiResponse(response);

      if (!response.ok) {
        setBackendOnline(true);
        const errorMessage =
          response.status === 400
            ? "Add a document to this workspace and try the question again."
            : response.status === 404
            ? "No matching content was found in the active document. Add or select a document and try again."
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
      setOllamaOnline(true);
      const totalSec = data.timings_seconds?.total_processing_time;
      const timingNote =
        typeof totalSec === "number"
          ? `\n\n---\n*Completed in ${totalSec.toFixed(2)}s*`
          : "";
      setAnswer(`${data.answer}${timingNote}`);
      setAiFindings(data.answer || "");
      setAnswerSources(Array.isArray(data.sources) ? data.sources : []);
      setChatHistory((history) => [
        {
          question: submittedQuestion,
          answer: data.answer || "",
          sources: Array.isArray(data.sources) ? data.sources : [],
        },
        ...history,
      ]);
    } catch (error) {
      setBackendOnline(false);
      const errorMessage = `Unable to connect to the private AI service. Check system availability and try again. (${error.message})`;
      setAnswer(errorMessage);
      setChatHistory((history) => [
        { question: submittedQuestion, answer: errorMessage, sources: [] },
        ...history,
      ]);
      console.error(error);
    } finally {
      setLoading(false);
    }
  };

  const uploadDocument = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    const lowerName = file.name.toLowerCase();
    const isPDF = file.type === "application/pdf" || lowerName.endsWith(".pdf");
    const isText = file.type === "text/plain" || lowerName.endsWith(".txt");
    const endpoint = isPDF
      ? `${API}/upload-pdf`
      : isText
      ? `${API}/upload-text`
      : `${API}/upload`;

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

    try {
      const response = await fetch(endpoint, {
        method: "POST",
        body: formData,
      });

      const data = await parseApiResponse(response);

      if (!response.ok) {
        setBackendOnline(true);
        console.error("Document upload failed:", data.error || response.status);
        throw new Error("The document could not be processed. Check that the file is supported and the service is available, then try again.");
      }

      setBackendOnline(true);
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
          filename: data.filename || file.name,
          status: isPDF ? "Ready for review" : isText ? "Ready for discovery" : "Analysis complete",
          pages: isPDF ? data.pages ?? (data.page_texts || []).length : undefined,
        },
        ...documents.filter((document) => document.filename !== (data.filename || file.name)),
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
          filename: data.filename || file.name,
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
  };

  const openSourcePage = async (source) => {
    const pageNumber = Number(source?.page);
    const sourceName = source?.source || documentReport?.filename || fileName;
    if (!sourceName || !Number.isInteger(pageNumber) || pageNumber < 1) return;
    if (source?.document_type && source.document_type !== "pdf") return;

    closePageViewer();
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
      const response = await fetch(
        `${API}/pdf-page/${encodeURIComponent(sourceName)}/${pageNumber}?${params.toString()}`
      );
      if (!response.ok) {
        const data = await parseApiResponse(response);
        console.error("PDF source page could not be opened:", data.error || response.status);
        throw new Error("This source page could not be opened. Try again or choose another reference.");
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

  const navigation = [
    { icon: "platform", label: "Platform" },
    { icon: "dashboard", label: "Dashboard" },
    { icon: "documents", label: "Documents" },
    { icon: "drawing", label: "Drawing Analysis" },
    { icon: "workflows", label: "AI Workflows" },
    { icon: "workspace", label: "AI Workspace" },
  ];

  return (
    <div className="app" data-view={activeNav.toLowerCase().replace(/\s+/g, "-")}>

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
                  : backendOnline && ollamaOnline
                  ? "WORKSPACE AVAILABLE"
                  : "SERVICE UNAVAILABLE"}
              </strong>
            </div>

            <div className="system-row">
              <span>Document service</span>
              <b>{!healthChecked ? "CHECKING" : backendOnline ? "AVAILABLE" : "UNAVAILABLE"}</b>
            </div>

            <div className="system-row">
              <span>Private AI service</span>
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
                Open workspace <Icon name="arrow" size={14} />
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
              WORKSPACE <span>/</span> {activeNav.toUpperCase()}
            </div>

            <h2>{{
              Platform: "Platform overview",
              Dashboard: "Operations overview",
              Documents: "Document intelligence",
              "Drawing Analysis": "Drawing analysis",
              "AI Workflows": "Intelligent workflows",
              "AI Workspace": "AI workspace",
            }[activeNav]}</h2>

            <p>
              Private intelligence for confidential industrial operations
            </p>
          </div>

          <div className="top-actions">

            <div className="connection">
              <span className={`green-dot ${healthChecked && !(backendOnline && ollamaOnline) ? "status-offline" : ""}`}></span>
              {!healthChecked
                ? "CHECKING AVAILABILITY"
                : backendOnline && ollamaOnline
                ? "PRIVATE SERVICE AVAILABLE"
                : "SERVICE UNAVAILABLE"}
            </div>

            <div className="model-chip">
              <span>◉</span>
              PRIVATE AI
              <small>ON-PREMISE</small>
            </div>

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
              <span className="section-label">A PRACTICAL NEXT STEP</span>
              <h3>Choose what needs your attention.</h3>
              <p>Bring a technical document, drawing or operational question into your private workspace.</p>
              <div className="dashboard-actions">
                <button className="dashboard-action" onClick={() => setActiveNav("Documents")}>
                  <span className="action-number">01</span>
                  <span><strong>Explore a document</strong><small>Upload a PDF or technical text</small></span>
                  <b>↗</b>
                </button>
                <button className="dashboard-action" onClick={() => setActiveNav("Drawing Analysis")}>
                  <span className="action-number">02</span>
                  <span><strong>Review an engineering drawing</strong><small>Inspect an image or drawing file</small></span>
                  <b>↗</b>
                </button>
                <button className="dashboard-action" onClick={() => setActiveNav("AI Workspace")}>
                  <span className="action-number">03</span>
                  <span><strong>Ask a technical question</strong><small>Search the knowledge available to this workspace</small></span>
                  <b>↗</b>
                </button>
              </div>
            </div>

            <div className="dashboard-secondary">
              <section className="workspace-summary">
                <div className="summary-heading">
                  <span className="section-label">CURRENT DOCUMENT</span>
                  <button type="button" onClick={() => setActiveNav("Documents")}>Add a document ↗</button>
                </div>
                {fileName ? (
                  <div className="summary-file">
                    <span className="file-mark">FILE</span>
                    <div>
                      <strong>{fileName}</strong>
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
                  <p className="empty-note">No document has been added to this workspace yet.</p>
                )}
              </section>

              <section className="workspace-summary">
                <div className="summary-heading">
                  <span className="section-label">RECENT DOCUMENT ACTIVITY</span>
                  <button type="button" onClick={() => setActiveNav("Documents")}>Add a document ↗</button>
                </div>
                {recentDocuments.length > 0 ? (
                  <div className="recent-document-list">
                    {recentDocuments.slice(0, 3).map((document, index) => (
                      <div className="recent-document" key={`${document.filename}-${index}`}>
                        <span className="file-mark">FILE</span>
                        <div>
                          <strong>{document.filename}</strong>
                          <small>
                            {document.status}
                            {typeof document.pages === "number" ? ` · ${document.pages} pages` : ""}
                          </small>
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="empty-note">Documents processed in this session will appear here.</p>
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
                    {!healthChecked ? "CHECKING" : backendOnline && ollamaOnline ? "AVAILABLE" : "ATTENTION"}
                  </span>
                </div>
                <div className="availability-row">
                  <span>Document processing</span>
                  <b>{!healthChecked ? "Checking" : backendOnline ? "Available" : "Unavailable"}</b>
                </div>
                <div className="availability-row">
                  <span>Private AI assistance</span>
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
                  <h3>{activeNav === "Documents" ? "Add to your industrial knowledge" : "Analyze an engineering drawing"}</h3>
                </div>
                {loading && <span className="live-badge">PROCESSING</span>}
              </div>

              <p className="tool-description">
                {activeNav === "Documents"
                  ? "Bring operating procedures, maintenance records and technical references into a searchable workspace."
                  : "Review an engineering image with private visual analysis and keep the original drawing in view."}
              </p>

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

              {fileName && (
                <div className="file-info">
                  <span className="file-mark">FILE</span>
                  <div>
                    <strong>{fileName}</strong>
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
                      alt={`Preview of ${fileName}`}
                      style={{ transform: `scale(${drawingZoom})` }}
                    />
                  </div>
                  <figcaption>{fileName}</figcaption>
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
                  <p className="aside-file-name">{fileName}</p>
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
                  {activeNav === "Drawing Analysis" && (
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
                    ? "The document you add will appear here with its processing summary and searchable source references."
                    : "Select a drawing to open its preview and analysis results in this workspace."}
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
                        <strong>{document.filename}</strong>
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
        {(answer || uploadStatus) && (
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
                    <strong>{documentReport.filename}</strong>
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
                        <strong>{source.source || "Uploaded document"}</strong>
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
        <section className="chat-panel" id="chat-section">

          <div className="chat-header">

            <div>
              <span className="section-label">04 / ASSISTANT</span>
              <h3>Ask Industrial AI</h3>
              <p>
                Query your private industrial knowledge base.
              </p>
            </div>

            <div className="chat-model">
              ◉ PRIVATE AI · ON-PREMISE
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
                    <p>Responses draw on the documents available in your workspace.</p>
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
                      <strong>{source.source || "Indexed document"}</strong>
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
