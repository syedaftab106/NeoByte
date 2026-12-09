export type Role = "user" | "assistant";
export type AudienceRole = "applicant" | "student" | "parent";

export interface Message {
  id: string;
  role: Role;
  content: string;
  sources?: string[];
  sourceDetails?: SourceReference[];
  createdAt: number;
  transcript?: string;
  error?: boolean;
}

export interface Conversation {
  id: string;
  title: string;
  updatedAt: number;
  messages: Message[];
  pinned?: boolean;
}

export interface ChatReply {
  answer: string;
  sources: string[];
  source_details?: SourceReference[];
  retrieved_count: number;
  selected_count: number;
}

export interface SourceReference {
  url: string | null;
  title: string;
  domain: string;
  source_label?: string | null;
  status: string;
  checked_at?: string | null;
  data_as_of?: string | null;
  category?: string | null;
  excerpt?: string | null;
}

export interface VoiceChatReply extends ChatReply {
  transcript: string;
  audio_url: string | null;
  audio_error: string | null;
}

export interface HistoryMessage {
  role: Role;
  content: string;
}

export interface Preferences {
  theme: "light" | "dark" | "system";
  autoPlay: boolean;
  voiceConversation: boolean;
  ttsEnabled: boolean;
  browserFallback: boolean;
  browserVoice: string;
  speechRate: number;
  audience: AudienceRole | "";
}

export interface CampusRecord {
  id: string;
  title: string;
  category: string;
  data_as_of: string | null;
  source: string;
  content: string;
  details: Record<string, unknown>;
}

export interface CampusProgramme {
  name: string;
  intake: number;
}

export interface AdmissionsJourneyData {
  data_as_of: string | null;
  programmes: CampusProgramme[];
  records: Record<string, CampusRecord>;
}

export interface EeeJourneyData {
  data_as_of: string | null;
  source: string;
  programme: CampusRecord;
  summary: {
    year_of_establishment: number;
    hod_person_name: string;
    sanctioned_intake: number;
    total_student_strength: number;
    faculty_count: number;
    laboratory_count: number;
    student_strength: Record<string, { boys: number; girls: number; total: number }>;
    faculty_strength: Record<string, number>;
    placements: Record<string, number | null>;
    placement_highlight: PlacementHighlight;
  };
  records: CampusRecord[];
}

export interface PlacementHighlight {
  student_name: string;
  usn: string;
  batch: string;
  company: string;
  selection: string;
  internship_stipend_inr_per_month: number;
  ppo: string;
  source_label: string;
}

export interface NeoByteAbout {
  description: string;
  creators: string[];
  guide: string;
  department: string;
  batch: string;
}

export interface CampusJourneyData {
  undergraduate: AdmissionsJourneyData;
  postgraduate: AdmissionsJourneyData;
  eee: EeeJourneyData;
  about: NeoByteAbout;
}
