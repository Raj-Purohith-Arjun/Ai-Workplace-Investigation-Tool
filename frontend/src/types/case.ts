export type CaseVerdict = "Policy/Law Broken" | "Policy/Law Not Broken" | "Uncertain";

export interface Case {
  id: string;
  submissionTimestamp: Date;
  originalScenario: string;
  llmInitialVerdict: CaseVerdict;
  llmExplanation: string;
  citations: string[];
  status: "pending" | "reviewed";
  reviewTimestamp?: Date;
  hrFinalVerdict?: Exclude<CaseVerdict, "Uncertain">;
  hrNotes?: string;
}

export interface User {
  id: string;
  email: string;
  role: "non-hr-manager" | "hr-manager";
}
