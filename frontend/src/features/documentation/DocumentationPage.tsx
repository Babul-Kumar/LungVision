import React, { useEffect, useState, useMemo } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import {
  Search,
  BookOpen,
  FileText,
  FolderOpen,
  Download,
  Copy,
  Check,
  ExternalLink,
  ArrowLeft,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import { docsApi, DocMetadata, DocDetailResponse, DocCategory, DocumentationAskResponse } from '@/services/api/docsApi';
import { apiClient } from '@/services/api/client';
import { useAppStore } from '@/store/useAppStore';
import { Card } from '@/components/common/Card';
import { Badge } from '@/components/common/Badge';
import { Button } from '@/components/common/Button';

export const DocumentationPage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialCategory = searchParams.get('category') || 'All';
  const initialQuery = searchParams.get('query') || '';
  const apiBaseUrl = (apiClient.defaults.baseURL || 'http://127.0.0.1:8000').replace(/\/+$/, '');

  const [categories, setCategories] = useState<DocCategory[]>([]);
  const [documents, setDocuments] = useState<DocMetadata[]>([]);
  const [selectedCategory, setSelectedCategory] = useState<string>(initialCategory);
  const [searchQuery, setSearchQuery] = useState<string>(initialQuery);
  const [loadingList, setLoadingList] = useState<boolean>(true);
  const [listError, setListError] = useState<string | null>(null);

  const [selectedDocPath, setSelectedDocPath] = useState<string | null>(null);
  const [activeDoc, setActiveDoc] = useState<DocDetailResponse | null>(null);
  const [loadingDoc, setLoadingDoc] = useState<boolean>(false);
  const [docError, setDocError] = useState<string | null>(null);
  const [copied, setCopied] = useState<boolean>(false);

  // RAG Intelligence State
  const [ragQuery, setRagQuery] = useState<string>(initialQuery);
  const [ragLoading, setRagLoading] = useState<boolean>(false);
  const [ragResponse, setRagResponse] = useState<DocumentationAskResponse | null>(null);
  const [ragError, setRagError] = useState<string | null>(null);

  useEffect(() => {
    const urlQuery = searchParams.get('query') || '';
    const urlCategory = searchParams.get('category') || 'All';
    if (urlQuery) {
      setSearchQuery(urlQuery);
      setRagQuery(urlQuery);
    }
    if (urlCategory) {
      setSelectedCategory(urlCategory);
    }
  }, [searchParams]);

  const handleAskRag = async (qText?: string) => {
    const q = (qText ?? ragQuery).trim();
    if (!q) return;
    setRagLoading(true);
    setRagError(null);
    try {
      const resp = await docsApi.askDocumentation(q, selectedCategory !== 'All' ? selectedCategory : undefined);
      setRagResponse(resp);
    } catch (err: any) {
      setRagError(err.message || 'Failed to query documentation intelligence service.');
    } finally {
      setRagLoading(false);
    }
  };

  // Load documentation index
  const loadLibrary = async () => {
    setLoadingList(true);
    setListError(null);
    try {
      const data = await docsApi.getLibrary();
      setCategories(data.categories || []);
      setDocuments(data.documents || []);
      if (data.documents && data.documents.length > 0 && !selectedDocPath) {
        setSelectedDocPath(data.documents[0].relative_path);
      }
    } catch (err: any) {
      setListError(err.message || 'Failed to load repository documentation library.');
    } finally {
      setLoadingList(false);
    }
  };

  useEffect(() => {
    loadLibrary();
  }, []);

  // Sync category changes with URL query parameter
  const handleSelectCategory = (cat: string) => {
    setSelectedCategory(cat);
    if (cat === 'All') {
      searchParams.delete('category');
    } else {
      searchParams.set('category', cat);
    }
    setSearchParams(searchParams, { replace: true });
  };

  // Filter documents by category and search query
  const filteredDocs = useMemo(() => {
    return documents.filter((doc) => {
      const matchesCategory =
        selectedCategory === 'All' || doc.category === selectedCategory;
      const q = searchQuery.toLowerCase().trim();
      const matchesSearch =
        !q ||
        doc.title.toLowerCase().includes(q) ||
        doc.filename.toLowerCase().includes(q) ||
        doc.relative_path.toLowerCase().includes(q) ||
        doc.summary.toLowerCase().includes(q);
      return matchesCategory && matchesSearch;
    });
  }, [documents, selectedCategory, searchQuery]);

  // Load active document content when selectedDocPath changes
  useEffect(() => {
    if (!selectedDocPath) return;

    let isMounted = true;
    const fetchDoc = async () => {
      setLoadingDoc(true);
      setDocError(null);
      try {
        const doc = await docsApi.getDocument(selectedDocPath);
        if (isMounted) {
          setActiveDoc(doc);
        }
      } catch (err: any) {
        if (isMounted) {
          setDocError(err.message || `Failed to read document at ${selectedDocPath}`);
          setActiveDoc(null);
        }
      } finally {
        if (isMounted) setLoadingDoc(false);
      }
    };

    fetchDoc();
    return () => {
      isMounted = false;
    };
  }, [selectedDocPath]);

  const copyContent = async () => {
    if (!activeDoc) return;
    try {
      await navigator.clipboard.writeText(activeDoc.content);
      setCopied(true);
      useAppStore.getState().addNotification('success', `Copied "${activeDoc.title}" to clipboard`);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      useAppStore.getState().addNotification('warning', 'Clipboard access unavailable in this browser context');
    }
  };

  const formatFileSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  return (
    <div className="space-y-6">
      {/* Header and Breadcrumb */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-[#e2e8f0]">
        <div>
          <div className="flex items-center gap-2 mb-1.5 text-xs text-[#74688b]">
            <Link
              to="/settings"
              className="flex items-center gap-1 hover:text-[#201536] transition-colors"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              <span>Settings</span>
            </Link>
            <span>/</span>
            <span className="text-[#201536] font-semibold">Documentation Library</span>
          </div>
          <h2 className="text-2xl font-bold tracking-tight text-[#201536] flex items-center gap-2.5">
            Documentation & User Guides
            <Badge variant="marigold" size="sm">
              {documents.length} Repository Documents
            </Badge>
          </h2>
          <p className="text-xs text-[#74688b] mt-1">
            Complete technical library discovered directly from repository specifications, validation audits, and API references.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <Button
            variant="outline"
            size="sm"
            onClick={loadLibrary}
            isLoading={loadingList}
            className="border-[#e2e8f0] bg-white text-[#201536] hover:bg-slate-50 shadow-xs"
          >
            <RefreshCw className="w-3.5 h-3.5 mr-1.5 text-amber-600" />
            <span>Rescan Library</span>
          </Button>
          <a
            href={`${apiBaseUrl}/docs`}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-amber-300 bg-amber-50 text-amber-900 text-xs font-medium hover:bg-amber-100 transition-colors shadow-xs"
          >
            <ExternalLink className="w-3.5 h-3.5 text-amber-700" />
            <span>FastAPI Interactive Docs</span>
          </a>
        </div>
      </div>

      {/* Documentation Intelligence & Semantic RAG Card */}
      <div className="bg-gradient-to-r from-amber-500/10 via-amber-500/5 to-purple-500/10 p-4 rounded-xl border border-amber-200/80 shadow-xs space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="w-7 h-7 rounded-lg bg-amber-500 text-white flex items-center justify-center shadow-xs">
              <Sparkles className="w-4 h-4" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-[#201536]">
                Documentation Intelligence & Technical Q&A Assistant
              </h3>
              <p className="text-[11px] text-[#74688b]">
                Semantic retrieval over all repository research manuals, model audits, and architecture docs.
              </p>
            </div>
          </div>
          {ragResponse && (
            <button
              type="button"
              onClick={() => setRagResponse(null)}
              className="text-xs text-slate-500 hover:text-slate-800"
            >
              Dismiss
            </button>
          )}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleAskRag();
          }}
          className="flex items-center gap-2"
        >
          <div className="relative flex-1">
            <input
              type="text"
              value={ragQuery}
              onChange={(e) => setRagQuery(e.target.value)}
              placeholder="Ask any technical question (e.g. 'How does CT couch air exclusion work?', 'What is Phase 7 MultiScale?')..."
              className="w-full px-3.5 py-2 text-xs rounded-lg border border-amber-300 bg-white text-[#201536] placeholder-[#74688b] focus:outline-none focus:ring-2 focus:ring-amber-500/30"
            />
          </div>
          <Button
            type="submit"
            size="sm"
            isLoading={ragLoading}
            className="bg-amber-500 hover:bg-amber-600 text-white text-xs px-4"
          >
            Ask AI
          </Button>
        </form>

        {/* Suggested Queries */}
        <div className="flex items-center gap-1.5 overflow-x-auto text-[11px]">
          <span className="text-slate-400 shrink-0 font-medium">Quick Queries:</span>
          {[
            'How does Phase 7 MultiScale work?',
            'What is the CT couch air fix?',
            'How does SSM reconstruct 3D lungs?',
            'Explain operating points A, B, and C',
          ].map((suggestion) => (
            <button
              key={suggestion}
              type="button"
              onClick={() => {
                setRagQuery(suggestion);
                handleAskRag(suggestion);
              }}
              className="shrink-0 px-2 py-0.5 rounded-md bg-white border border-amber-200 text-amber-900 hover:bg-amber-100 transition-colors"
            >
              {suggestion}
            </button>
          ))}
        </div>

        {/* RAG Answer Display */}
        {ragResponse && (
          <div className="p-3.5 bg-white rounded-lg border border-amber-200 space-y-2 mt-2 animate-panel-enter">
            <div className="flex items-center justify-between text-[11px] text-[#74688b] border-b border-slate-100 pb-1.5">
              <span className="font-semibold text-amber-800">Authoritative Answer</span>
              <span>
                Searched {ragResponse.total_documents_searched} sections in {ragResponse.latency_ms} ms
              </span>
            </div>
            <p className="text-xs text-slate-800 leading-relaxed whitespace-pre-line">
              {ragResponse.answer}
            </p>

            {ragResponse.citations.length > 0 && (
              <div className="pt-2 border-t border-slate-100">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 block mb-1">
                  Source Citations:
                </span>
                <div className="flex flex-wrap gap-1.5">
                  {ragResponse.citations.map((c, idx) => (
                    <button
                      key={idx}
                      type="button"
                      onClick={() => {
                        setSelectedDocPath(c.relative_path);
                      }}
                      className="inline-flex items-center gap-1 text-[11px] font-mono px-2 py-1 rounded bg-slate-50 border border-slate-200 text-slate-700 hover:bg-amber-50 hover:text-amber-900 hover:border-amber-300 transition-all text-left"
                      title={c.snippet}
                    >
                      <FileText className="w-3 h-3 text-amber-600 shrink-0" />
                      <span className="truncate max-w-[220px]">{c.title}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {ragError && (
          <div className="p-2.5 bg-rose-50 rounded-lg border border-rose-200 text-xs text-rose-800">
            {ragError}
          </div>
        )}
      </div>

      {/* Search and Category Filter Bar */}
      <div className="space-y-3 bg-white p-4 rounded-xl border border-[#e2e8f0] shadow-xs">
        <div className="relative">
          <Search className="w-4 h-4 text-[#74688b] absolute left-3.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search across all guides, technical audits, model specifications, and API docs..."
            className="w-full pl-10 pr-4 py-2 text-sm rounded-lg border border-[#e2e8f0] bg-[#f8fafc] text-[#201536] placeholder-[#74688b] focus:outline-none focus:ring-2 focus:ring-amber-500/20 focus:border-amber-500 transition-all"
          />
          {searchQuery && (
            <button
              onClick={() => setSearchQuery('')}
              className="absolute right-3 top-1/2 -translate-y-1/2 text-xs text-[#74688b] hover:text-[#201536] bg-slate-200 hover:bg-slate-300 px-1.5 py-0.5 rounded"
            >
              Clear
            </button>
          )}
        </div>

        {/* Categories Chips */}
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1 text-xs no-scrollbar">
          <button
            onClick={() => handleSelectCategory('All')}
            className={`px-3 py-1.5 rounded-lg whitespace-nowrap font-medium transition-all ${
              selectedCategory === 'All'
                ? 'bg-amber-500 text-white shadow-xs'
                : 'bg-slate-100 text-[#74688b] hover:bg-slate-200 hover:text-[#201536]'
            }`}
          >
            All Categories ({documents.length})
          </button>
          {categories.map((cat) => (
            <button
              key={cat.name}
              onClick={() => handleSelectCategory(cat.name)}
              className={`px-3 py-1.5 rounded-lg whitespace-nowrap font-medium transition-all ${
                selectedCategory === cat.name
                  ? 'bg-amber-500 text-white shadow-xs'
                  : 'bg-slate-100 text-[#74688b] hover:bg-slate-200 hover:text-[#201536]'
              }`}
            >
              {cat.name} ({cat.count})
            </button>
          ))}
        </div>
      </div>

      {/* Main Split Layout: Document Explorer & Content Viewer */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 min-h-[600px]">
        {/* Left Master List: Document Cards (5 cols) */}
        <div className="lg:col-span-5 space-y-2.5 max-h-[750px] overflow-y-auto pr-1">
          {loadingList ? (
            <div className="p-8 text-center text-sm text-[#74688b] bg-white rounded-xl border border-[#e2e8f0]">
              <RefreshCw className="w-5 h-5 mx-auto mb-2 text-amber-600 animate-spin" />
              Scanning repository documents...
            </div>
          ) : listError ? (
            <div className="p-4 bg-rose-50 text-rose-800 text-xs rounded-xl border border-rose-200">
              {listError}
            </div>
          ) : filteredDocs.length === 0 ? (
            <div className="p-8 text-center text-sm text-[#74688b] bg-white rounded-xl border border-[#e2e8f0]">
              <FolderOpen className="w-6 h-6 mx-auto mb-2 text-slate-300" />
              No documents match your query "{searchQuery}".
            </div>
          ) : (
            filteredDocs.map((doc) => {
              const isSelected = selectedDocPath === doc.relative_path;
              return (
                <div
                  key={doc.id}
                  data-testid="doc-card"
                  role="button"
                  tabIndex={0}
                  onClick={() => setSelectedDocPath(doc.relative_path)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      setSelectedDocPath(doc.relative_path);
                    }
                  }}
                  className={`p-3.5 rounded-xl border text-left cursor-pointer transition-all ${
                    isSelected
                      ? 'bg-amber-50/70 border-amber-400 shadow-xs ring-1 ring-amber-400/30'
                      : 'bg-white border-[#e2e8f0] hover:border-slate-300 hover:bg-slate-50/50'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <FileText
                        className={`w-4 h-4 shrink-0 ${
                          isSelected ? 'text-amber-600' : 'text-[#74688b]'
                        }`}
                      />
                      <span
                        data-testid="doc-card-title"
                        className="font-semibold text-xs text-[#201536] line-clamp-1"
                      >
                        {doc.title}
                      </span>
                    </div>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-100 text-[#74688b] shrink-0 border border-[#e2e8f0]">
                      {doc.category}
                    </span>
                  </div>

                  <p className="text-[11px] text-[#74688b] mt-1.5 line-clamp-2 leading-relaxed">
                    {doc.summary}
                  </p>

                  <div className="flex items-center justify-between mt-2.5 pt-2 border-t border-slate-100 text-[10px] text-[#74688b] font-mono">
                    <span className="truncate max-w-[200px]" title={doc.relative_path}>
                      {doc.relative_path}
                    </span>
                    <span>{formatFileSize(doc.size_bytes)}</span>
                  </div>
                </div>
              );
            })
          )}
        </div>

        {/* Right Detail Viewer: Markdown Reader (7 cols) */}
        <div className="lg:col-span-7">
          <Card className="h-full min-h-[500px] max-h-[750px] flex flex-col p-0 border-[#e2e8f0] bg-white shadow-xs overflow-hidden">
            {loadingDoc ? (
              <div className="flex-1 p-6 space-y-4 animate-panel-enter">
                <div className="flex items-center justify-between border-b border-[#e2e8f0] pb-4">
                  <div className="space-y-2">
                    <div className="h-4 w-32 rounded skeleton-shimmer" />
                    <div className="h-5 w-64 rounded skeleton-shimmer" />
                  </div>
                  <RefreshCw className="w-5 h-5 text-amber-600 animate-spin" />
                </div>
                <div className="space-y-2.5 pt-2">
                  <div className="h-3.5 w-full rounded skeleton-shimmer" />
                  <div className="h-3.5 w-11/12 rounded skeleton-shimmer" />
                  <div className="h-3.5 w-4/5 rounded skeleton-shimmer" />
                  <div className="h-3.5 w-full rounded skeleton-shimmer" />
                  <div className="h-3.5 w-3/4 rounded skeleton-shimmer" />
                </div>
              </div>
            ) : docError ? (
              <div className="flex-1 flex flex-col items-center justify-center p-8 text-rose-700">
                <span className="text-sm font-semibold">Error Loading Document</span>
                <p className="text-xs mt-1 text-rose-600">{docError}</p>
              </div>
            ) : activeDoc ? (
              <div key={activeDoc.relative_path} className="flex flex-col flex-1 min-h-0 animate-panel-enter">
                {/* Document Top Bar */}
                <div className="p-4 border-b border-[#e2e8f0] bg-slate-50/80 flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2 mb-1">
                      <span className="text-[10px] font-mono font-medium px-2 py-0.5 rounded bg-amber-100 text-amber-900 border border-amber-300">
                        {activeDoc.category}
                      </span>
                      <span className="text-xs text-slate-300">·</span>
                      <span className="text-[11px] font-mono text-[#74688b]">
                        {activeDoc.relative_path}
                      </span>
                    </div>
                    <h3 className="text-base font-bold text-[#201536]">
                      {activeDoc.title}
                    </h3>
                    <div className="flex items-center gap-3 text-[10px] text-[#74688b] font-mono mt-1">
                      <span>{activeDoc.word_count.toLocaleString()} words</span>
                      <span>·</span>
                      <span>{formatFileSize(activeDoc.size_bytes)}</span>
                      <span>·</span>
                      <span>Updated {new Date(activeDoc.last_modified).toLocaleDateString()}</span>
                    </div>
                  </div>

                  {/* Actions */}
                  <div className="flex items-center gap-2">
                    <button
                      onClick={copyContent}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] bg-white text-xs text-[#201536] hover:bg-slate-50 transition-colors shadow-xs"
                      title="Copy raw markdown to clipboard"
                    >
                      {copied ? (
                        <>
                          <Check className="w-3.5 h-3.5 text-emerald-600" />
                          <span className="text-emerald-700 font-medium">Copied</span>
                        </>
                      ) : (
                        <>
                          <Copy className="w-3.5 h-3.5 text-[#74688b]" />
                          <span>Copy</span>
                        </>
                      )}
                    </button>
                    <a
                      href={docsApi.getRawUrl(activeDoc.relative_path)}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] bg-white text-xs text-[#201536] hover:bg-slate-50 transition-colors shadow-xs"
                      title="Open raw file in new tab"
                    >
                      <Download className="w-3.5 h-3.5 text-[#74688b]" />
                      <span>Raw</span>
                    </a>
                  </div>
                </div>

                {/* Markdown Reader Body */}
                <div className="flex-1 overflow-y-auto p-6 bg-white font-mono text-xs leading-relaxed text-[#201536]">
                  <pre className="whitespace-pre-wrap font-sans text-xs text-[#201536] leading-relaxed">
                    {activeDoc.content}
                  </pre>
                </div>
              </div>
            ) : (
              <div className="flex-1 flex flex-col items-center justify-center p-8 text-[#74688b]">
                <BookOpen className="w-8 h-8 text-slate-300 mb-2" />
                <span className="text-sm font-medium">Select a document to begin reading</span>
                <span className="text-xs text-slate-400 mt-1">
                  Browse by category or search by keyword on the left.
                </span>
              </div>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
};
