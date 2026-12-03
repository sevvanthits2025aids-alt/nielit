import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import jsPDF from "jspdf";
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

function App() {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [structuredAnalysis, setStructuredAnalysis] = useState(null);
  const [previewImageDataUrl, setPreviewImageDataUrl] = useState("");
  const [uploadStatus, setUploadStatus] = useState("");
  const [fileName, setFileName] = useState("");
  const [loading, setLoading] = useState(false);
  const [activeNav, setActiveNav] = useState("Dashboard");
  const [backendOnline, setBackendOnline] = useState(true);
  const [ollamaOnline, setOllamaOnline] = useState(true);
  const [documentReport, setDocumentReport] = useState(null);
  const [aiFindings, setAiFindings] = useState("");
  const [answerSources, setAnswerSources] = useState([]);
  const [chunkQuery, setChunkQuery] = useState("");
  const [chunkPage, setChunkPage] = useState(1);
  const [expandedChunks, setExpandedChunks] = useState({});
  const [pageViewer, setPageViewer] = useState(null);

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
      const chunkCount = info.chunks ?? (info.indexed_chunks || []).length;
      const seconds = info.processing_time_seconds;

      drawSectionHeading("1. Document Information");
      drawKeyValue("Filename", info.filename || fileName);
      drawKeyValue("Total PDF pages", pageCount);
      drawKeyValue("Total chunks", chunkCount);
      if (typeof seconds === "number") {
        drawKeyValue("Processing time", `${seconds.toFixed(2)} seconds`);
      }
      drawKeyValue(
        "Index",
        info.cache_hit ? "Existing local index reused" : "Indexed during this upload"
      );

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
        : "No question has been asked yet. Ask the local model about this document to add findings.";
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
          "No retrieved source chunks yet. Evidence is added after a question is answered."
        );
      } else {
        answerSources.forEach((source, index) => {
          drawKeyValue(
            "Reference",
            `${index + 1}. ${source.source || info.filename || "Uploaded document"}`
          );
          drawKeyValue("PDF page", formatPageLabel(source.page));
          drawKeyValue("Chunk ID", source.chunk_id || "Not stored");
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
        if (data.active_document) {
          setFileName((prev) => prev || data.active_document);
          setUploadStatus((prev) => prev || "Active document loaded");
        }
      } catch {
        if (!active) return;
        setBackendOnline(false);
        setOllamaOnline(false);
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
        body: JSON.stringify({ question }),
      });

      const data = await parseApiResponse(response);

      if (!response.ok) {
        setBackendOnline(true);
        setAnswer(`❌ ${data.error || "Request failed."}`);
        return;
      }

      setBackendOnline(true);
      setOllamaOnline(true);
      const totalSec = data.timings_seconds?.total_processing_time;
      const timingNote =
        typeof totalSec === "number"
          ? `\n\n---\n*Processed locally (${data.pipeline_mode || "rag"}) in ${totalSec.toFixed(2)}s*`
          : "";
      setAnswer(`${data.answer}${timingNote}`);
      setAiFindings(data.answer || "");
      setAnswerSources(Array.isArray(data.sources) ? data.sources : []);
    } catch (error) {
      setBackendOnline(false);
      setAnswer(
        `❌ Unable to reach the Flask backend at ${API} (${error.message}). Please ensure api.py is running.`
      );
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
        throw new Error(data.error || `Upload failed (HTTP ${response.status})`);
      }

      setBackendOnline(true);
      const totalSec = data.timings_seconds?.total_processing_time;
      const statusSuffix =
        typeof totalSec === "number" ? ` (${totalSec.toFixed(2)}s)` : "";
      setUploadStatus(
        `${data.message || "Document processed successfully"}${statusSuffix}`
      );
      setStructuredAnalysis(data.structured_analysis || null);
      setAnswer(data.analysis || "No analysis returned.");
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
          ? `Cannot reach Flask backend at ${API}: ${error.message}`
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

    try {
      const params = new URLSearchParams();
      if (source?.chunk_id) params.set("chunk_id", source.chunk_id);
      const response = await fetch(
        `${API}/pdf-page/${encodeURIComponent(sourceName)}/${pageNumber}?${params.toString()}`
      );
      if (!response.ok) {
        const data = await parseApiResponse(response);
        throw new Error(data.error || "Could not open that PDF page.");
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
    const haystack = `${chunk.chunk_id || ""} ${chunk.page ?? ""} ${chunk.text || ""}`.toLowerCase();
    return haystack.includes(normalizedChunkQuery);
  });
  const chunkPageCount = Math.max(1, Math.ceil(filteredChunks.length / CHUNK_PAGE_SIZE));
  const safeChunkPage = Math.min(chunkPage, chunkPageCount);
  const visibleChunks = filteredChunks.slice(
    (safeChunkPage - 1) * CHUNK_PAGE_SIZE,
    safeChunkPage * CHUNK_PAGE_SIZE
  );

  const navigation = [
    { icon: "⌂", label: "Dashboard" },
    { icon: "◈", label: "Documents" },
    { icon: "✦", label: "AI Agents" },
    { icon: "◌", label: "AI Chat" },
    { icon: "⚙", label: "Settings" },
  ];

  return (
    <div className="app">

      {/* Hidden upload */}
      <input
        id="fileInput"
        type="file"
        accept=".jpg,.jpeg,.png,.webp,.txt,.pdf"
        hidden
        onChange={uploadDocument}
      />

      {/* SIDEBAR */}
      <aside className="sidebar">

        <div className="brand">
          <div className="brand-logo">◆</div>

          <div>
            <h1>INDUSTRIAL AI</h1>
            <span>WORKBENCH v1.0</span>
          </div>
        </div>

        <div className="nav-title">WORKSPACE</div>

        <nav>
          {navigation.map((item) => (
            <button
              key={item.label}
              className={activeNav === item.label ? "nav-item active" : "nav-item"}
              onClick={() => {
                setActiveNav(item.label);

                if (item.label === "Documents") {
                  document.getElementById("fileInput").click();
                }

                if (item.label === "AI Chat") {
                  document
                    .getElementById("chat-section")
                    ?.scrollIntoView({ behavior: "smooth" });
                }
              }}
            >
              <span className="nav-icon">{item.icon}</span>
              {item.label}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">

          <div className="security-card">
            <div className="security-icon">🔒</div>

            <div>
              <strong>SECURE MODE</strong>
              <small>Air-gapped environment</small>
            </div>

            <span className="green-dot"></span>
          </div>

          <div className="system-card">
            <div className="system-header">
              <span className="pulse-dot"></span>
              <strong>{backendOnline ? "SYSTEM ONLINE" : "BACKEND OFFLINE"}</strong>
            </div>

            <div className="system-row">
              <span>Backend</span>
              <b>{backendOnline ? "5000" : "OFF"}</b>
            </div>

            <div className="system-row">
              <span>AI Engine</span>
              <b>{ollamaOnline ? "LOCAL" : "WAIT"}</b>
            </div>
          </div>

        </div>
      </aside>

      {/* MAIN */}
      <main className="main">

        {/* TOP BAR */}
        <header className="topbar">

          <div>
            <div className="breadcrumb">
              WORKSPACE <span>/</span> {activeNav.toUpperCase()}
            </div>

            <h2>Industrial AI Command Center</h2>

            <p>
              Sovereign intelligence for confidential industrial operations
            </p>
          </div>

          <div className="top-actions">

            <div className="connection">
              <span className="green-dot"></span>
              {backendOnline ? "LOCAL CONNECTION" : "BACKEND UNREACHABLE"}
            </div>

            <div className="model-chip">
              <span>◉</span>
              QWEN 2.5 VL
              <small>3B</small>
            </div>

          </div>

        </header>

        {/* HERO */}
        <section className="hero">

          <div>
            <div className="hero-label">
              <span></span>
              SOVEREIGN AI PLATFORM
            </div>

            <h1>
              Intelligence that stays
              <br />
              <span>inside your machine.</span>
            </h1>

            <p>
              Analyze engineering drawings, search technical knowledge,
              and collaborate with specialized AI agents — completely offline.
            </p>

            <div className="hero-buttons">

              <button
                className="primary-btn"
                onClick={() =>
                  document.getElementById("fileInput").click()
                }
              >
                <span>＋</span>
                Analyze Drawing
              </button>

              <button
                className="secondary-btn"
                onClick={() =>
                  document
                    .getElementById("chat-section")
                    ?.scrollIntoView({ behavior: "smooth" })
                }
              >
                Ask Industrial AI →
              </button>

            </div>
          </div>

          <div className="hero-visual">

            <div className="orbit orbit-one"></div>
            <div className="orbit orbit-two"></div>

            <div className="core">
              <span>AI</span>
              <small>LOCAL</small>
            </div>

            <div className="floating-node node-one">⌁</div>
            <div className="floating-node node-two">◇</div>
            <div className="floating-node node-three">◈</div>

          </div>

        </section>

        {/* METRICS */}
        <section className="metrics">

          <div className="metric-card">
            <div className="metric-icon">◈</div>
            <div>
              <span>AI ENGINE</span>
              <strong>Qwen 2.5 VL</strong>
            </div>
            <em>ACTIVE</em>
          </div>

          <div className="metric-card">
            <div className="metric-icon">⌁</div>
            <div>
              <span>AGENT NETWORK</span>
              <strong>3 Agents</strong>
            </div>
            <em>READY</em>
          </div>

          <div className="metric-card">
            <div className="metric-icon">▣</div>
            <div>
              <span>KNOWLEDGE BASE</span>
              <strong>ChromaDB</strong>
            </div>
            <em>ONLINE</em>
          </div>

          <div className="metric-card">
            <div className="metric-icon">🔒</div>
            <div>
              <span>DATA SECURITY</span>
              <strong>Zero Cloud</strong>
            </div>
            <em>SECURE</em>
          </div>

        </section>

        {/* DRAWING + AGENTS */}
        <section className="workspace-grid">

          {/* UPLOAD */}
          <div className="panel drawing-panel">

            <div className="panel-header">

              <div>
                <span className="section-label">01 / VISION</span>
                <h3>Engineering Drawing Analysis</h3>
              </div>

              <span className="live-badge">
                ● LIVE
              </span>

            </div>

            <div
              className="upload-zone"
              onClick={() =>
                document.getElementById("fileInput").click()
              }
            >

              <div className="upload-symbol">
                ◫
              </div>

              <h4>
                Drop engineering drawing here
              </h4>

              <p>
                JPG · PNG · WEBP · PDF · TXT
              </p>

              <button className="upload-btn">
                Select Drawing
              </button>

            </div>

            {fileName && (
              <div className="file-info">
                <span>📐</span>

                <div>
                  <strong>{fileName}</strong>
                  <small>{uploadStatus}</small>
                </div>

                {loading ? (
                  <span className="spinner"></span>
                ) : (
                  <span className="success-check">✓</span>
                )}
              </div>
            )}

          </div>

          {/* AGENT PIPELINE */}
          <div className="panel agent-panel">

            <div className="panel-header">

              <div>
                <span className="section-label">02 / AGENTS</span>
                <h3>Multi-Agent Pipeline</h3>
              </div>

              <span className="agent-count">
                3 ACTIVE
              </span>

            </div>

            <div className="agent-flow">

              <div className="agent-step">
                <div className="agent-number">01</div>
                <div className="agent-info">
                  <strong>Planner</strong>
                  <small>Task decomposition</small>
                </div>
                <span className="agent-status">✓</span>
              </div>

              <div className="flow-line"></div>

              <div className="agent-step active-agent">
                <div className="agent-number">02</div>
                <div className="agent-info">
                  <strong>Vision Analyst</strong>
                  <small>Drawing understanding</small>
                </div>
                <span className="agent-status">●</span>
              </div>

              <div className="flow-line"></div>

              <div className="agent-step">
                <div className="agent-number">03</div>
                <div className="agent-info">
                  <strong>Researcher</strong>
                  <small>Knowledge retrieval</small>
                </div>
                <span className="agent-status">✓</span>
              </div>

              <div className="flow-line"></div>

              <div className="agent-step">
                <div className="agent-number">04</div>
                <div className="agent-info">
                  <strong>Finalizer</strong>
                  <small>Response synthesis</small>
                </div>
                <span className="agent-status">○</span>
              </div>

            </div>

          </div>

        </section>

        {/* ANALYSIS RESULT */}
        {(answer || uploadStatus) && (
          <section className="result-panel">

            <div className="result-header">

              <div>
                <span className="section-label">03 / OUTPUT</span>
                <h3>AI Analysis Result</h3>
              </div>

              <div className="result-status">
                {loading ? "PROCESSING..." : "ANALYSIS READY"}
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
                    <span>Chunks</span>
                    <strong>{documentReport.chunks ?? indexedChunks.length}</strong>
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

                <h4>Extracted text by PDF page</h4>
                {(documentReport.page_texts || []).length === 0 ? (
                  <p className="empty-note">No extracted page text was returned for this file.</p>
                ) : (
                  (documentReport.page_texts || []).map((page) => (
                    <article className="page-group" key={`page-${page.page}`}>
                      <header>
                        <strong>{formatPageLabel(page.page)}</strong>
                        {page.text_origin === "indexed_chunks" && (
                          <small>Recovered from indexed text. OCR was not run again.</small>
                        )}
                      </header>
                      <pre>{page.text}</pre>
                    </article>
                  ))
                )}

                <div className="chunk-explorer">
                  <div className="chunk-explorer-header">
                    <h4>Chunk explorer</h4>
                    <span>
                      {filteredChunks.length} of {indexedChunks.length} chunks
                    </span>
                  </div>
                  <input
                    className="chunk-search"
                    value={chunkQuery}
                    onChange={(event) => {
                      setChunkQuery(event.target.value);
                      setChunkPage(1);
                    }}
                    placeholder="Search chunk text, chunk ID, or PDF page"
                  />
                  {visibleChunks.length === 0 ? (
                    <p className="empty-note">No chunks match that search.</p>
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
                              <strong>{chunk.chunk_id || "Chunk ID not stored"}</strong>
                              <small>{formatPageLabel(chunk.page)}</small>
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
                      <small>{source.chunk_id || "Chunk ID not stored"}</small>
                      <pre>{source.text || "No evidence text was stored for this chunk."}</pre>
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
                <button type="button" className="text-btn" onClick={closePageViewer}>
                  Close
                </button>
              </header>
              {pageViewer.error && <p className="empty-note">{pageViewer.error}</p>}
              {pageViewer.imageUrl && (
                <img
                  src={pageViewer.imageUrl}
                  alt={`${pageViewer.filename} PDF page ${pageViewer.page}`}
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
              ◉ QWEN 2.5 3B
            </div>

          </div>

          <div className="chat-input-area">

            <textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask something about machine maintenance, safety, drawings..."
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
          <span>LOCAL • PRIVATE • SOVEREIGN</span>
          <span>© 2026</span>
        </footer>

      </main>
    </div>
  );
}

export default App;
