import { Case, User } from "@/types/case";

// Simulated database using localStorage for prototype
const STORAGE_KEYS = {
  CASES: "grace_cases",
  CURRENT_USER: "grace_current_user",
  USERS: "grace_users",
};

// Initialize with demo users
const initializeUsers = () => {
  const users = getUsers();
  if (users.length === 0) {
    const demoUsers: User[] = [
      { id: "1", email: "manager@company.com", role: "non-hr-manager" },
      { id: "2", email: "hr@company.com", role: "hr-manager" },
    ];
    localStorage.setItem(STORAGE_KEYS.USERS, JSON.stringify(demoUsers));
  }
};

export const getUsers = (): User[] => {
  const data = localStorage.getItem(STORAGE_KEYS.USERS);
  return data ? JSON.parse(data) : [];
};

export const getCurrentUser = (): User | null => {
  const data = localStorage.getItem(STORAGE_KEYS.CURRENT_USER);
  return data ? JSON.parse(data) : null;
};

export const setCurrentUser = (user: User | null) => {
  if (user) {
    localStorage.setItem(STORAGE_KEYS.CURRENT_USER, JSON.stringify(user));
  } else {
    localStorage.removeItem(STORAGE_KEYS.CURRENT_USER);
  }
};

export const login = (email: string, password: string): User | null => {
  initializeUsers();
  // Simple authentication for prototype (password is "demo123" for all users)
  if (password !== "demo123") return null;
  
  const users = getUsers();
  const user = users.find(u => u.email === email);
  if (user) {
    setCurrentUser(user);
    return user;
  }
  return null;
};

export const logout = () => {
  setCurrentUser(null);
};

export const getCases = (): Case[] => {
  const data = localStorage.getItem(STORAGE_KEYS.CASES);
  if (!data) return [];
  
  const cases = JSON.parse(data);
  // Convert date strings back to Date objects
  return cases.map((c: any) => ({
    ...c,
    submissionTimestamp: new Date(c.submissionTimestamp),
    reviewTimestamp: c.reviewTimestamp ? new Date(c.reviewTimestamp) : undefined,
  }));
};

export const getPendingCases = (): Case[] => {
  return getCases().filter(c => c.status === "pending");
};

export const addCase = (caseData: Omit<Case, "id" | "submissionTimestamp" | "status">): Case => {
  const cases = getCases();
  const newCase: Case = {
    ...caseData,
    id: Date.now().toString(),
    submissionTimestamp: new Date(),
    status: caseData.llmInitialVerdict === "Uncertain" ? "pending" : "reviewed",
  };
  cases.push(newCase);
  localStorage.setItem(STORAGE_KEYS.CASES, JSON.stringify(cases));
  return newCase;
};

export const updateCase = (id: string, updates: Partial<Case>): Case | null => {
  const cases = getCases();
  const index = cases.findIndex(c => c.id === id);
  if (index === -1) return null;
  
  cases[index] = { ...cases[index], ...updates };
  localStorage.setItem(STORAGE_KEYS.CASES, JSON.stringify(cases));
  return cases[index];
};
