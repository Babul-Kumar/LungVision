import { apiClient } from './client';

export interface DocMetadata {
  id: string;
  title: string;
  filename: string;
  relative_path: string;
  category: string;
  size_bytes: number;
  last_modified: string;
  summary: string;
}

export interface DocCategory {
  name: string;
  count: number;
}

export interface DocLibraryResponse {
  total_documents: number;
  categories: DocCategory[];
  documents: DocMetadata[];
}

export interface DocDetailResponse {
  id: string;
  title: string;
  filename: string;
  relative_path: string;
  category: string;
  size_bytes: number;
  last_modified: string;
  content: string;
  word_count: number;
}

export interface DocCitation {
  title: string;
  relative_path: string;
  snippet: string;
  relevance_score: number;
}

export interface DocumentationAskResponse {
  query: string;
  answer: string;
  citations: DocCitation[];
  total_documents_searched: number;
  latency_ms: number;
}

export const docsApi = {
  getLibrary: async (): Promise<DocLibraryResponse> => {
    const res = await apiClient.get<DocLibraryResponse>('/api/v1/documentation');
    return res.data;
  },

  getDocument: async (path: string): Promise<DocDetailResponse> => {
    const res = await apiClient.get<DocDetailResponse>('/api/v1/documentation/document', {
      params: { path },
    });
    return res.data;
  },

  askDocumentation: async (query: string, category?: string): Promise<DocumentationAskResponse> => {
    const res = await apiClient.post<DocumentationAskResponse>('/api/v1/documentation/ask', {
      query,
      category,
    });
    return res.data;
  },

  getRawUrl: (path: string): string => {
    const baseURL = apiClient.defaults.baseURL || 'http://127.0.0.1:8000';
    return `${baseURL}/api/v1/documentation/raw?path=${encodeURIComponent(path)}`;
  },
};
