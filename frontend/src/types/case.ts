// src/types/case.ts

export type CaseVerdict = "Broken" | "Not Broken" | "Uncertain";

// 1. Define a new type for our rich citation objects
export type Citation = {
  category: string;
  content: string;
  source_file: string;
  page_number: string;
  [key: string]: any; // Allow other properties
};

// 2. Update the Case type to use Citation[]
export type Case = {
  id: string;
  original_scenario: string;
  manager_email: string;
  status: "Uncertain" | "Reviewed" | "Closed";
  
  // AI Analysis
  llm_initial_verdict: CaseVerdict;
  llm_explanation: string;
  citations: Citation[]; // This was string[]

  // HR Review
  hr_final_verdict?: CaseVerdict | null;
  hr_notes?: string | null;
  
  // Timestamps
  submission_timestamp: Date;
  review_timestamp?: Date | null;
};