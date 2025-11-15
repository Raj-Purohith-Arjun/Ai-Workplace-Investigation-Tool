import { useState, useEffect, useMemo, useCallback } from "react";
import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { getCurrentUser, logout } from "@/lib/storage";
// --- 1. IMPORT THE NEW CITATION TYPE ---
import { Case, CaseVerdict, Citation } from "@/types/case";
import { AlertCircle, CheckCircle, HelpCircle, LogOut, Clock, Loader2, ListChecks, CheckSquare } from "lucide-react";
import { useToast } from "@/hooks/use-toast";

import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogFooter,
  DialogClose,
} from "@/components/ui/dialog";

// Type for the raw LLM API Response
type ApiCitationItem = {
  content: string;
  source_file: string;
  page_number: string;
  [key: string]: any;
};

type LlmApiResponse = {
  label: CaseVerdict;
  Explanation: string;
  filtered_citations?: {
    federal: ApiCitationItem[];
    state: ApiCitationItem[];
    company: ApiCitationItem[];
  };
  [key: string]: any;
};

/**
 * --- 2. UPDATED HELPER FUNCTION ---
 * Flattens the complex citation object from the API
 * into a simple array of our new Citation type.
 */
const flattenCitations = (citationsObj: LlmApiResponse['filtered_citations']): Citation[] => {
  if (!citationsObj) return [];

  const allCitations: Citation[] = [];
  
  const processCategory = (category: string, items: ApiCitationItem[]) => {
    items.forEach(item => {
      allCitations.push({
        ...item, // This includes content, source_file, page_number
        category: category, 
      });
    });
  };

  processCategory("Federal", citationsObj.federal || []);
  processCategory("State", citationsObj.state || []);
  processCategory("Company", citationsObj.company || []);

  return allCitations;
};
// --- END UPDATE ---


const Chatbot = () => {
  const [scenario, setScenario] = useState("");
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  
  // --- 3. UPDATED RESULT STATE ---
  const [result, setResult] = useState<{
    verdict: CaseVerdict;
    explanation: string;
    citations: Citation[]; // Was string[]
  } | null>(null);
  
  const GRACE_API_URL = import.meta.env.VITE_GRACE_API_URL;
  const navigate = useNavigate();
  const { toast } = useToast();
  const user = getCurrentUser();

  const [myCases, setMyCases] = useState<Case[]>([]);
  const [isCasesLoading, setIsCasesLoading] = useState(true);
  
  const [viewingCase, setViewingCase] = useState<Case | null>(null);

  const fetchCases = useCallback(async () => {
    if (!user?.email) {
      setIsCasesLoading(false);
      return;
    }

    try {
      const params = new URLSearchParams({ manager_email: user.email });
      const response = await fetch(`${GRACE_API_URL}/api/cases?${params.toString()}`);
      
      if (response.ok) {
        // Data now comes in with the full citation objects
        const data: Case[] = await response.json();
        const formattedData = data.map(c => ({
          ...c,
          submission_timestamp: new Date(c.submission_timestamp),
          review_timestamp: c.review_timestamp ? new Date(c.review_timestamp) : null,
          // Ensure citations is always an array
          citations: Array.isArray(c.citations) ? c.citations : [],
        }));
        setMyCases(formattedData);
      } else {
        if (isCasesLoading) {
          toast({ variant: "destructive", title: "Failed to load case history" });
        }
      }
    } catch (error) {
      if (isCasesLoading) {
        toast({ variant: "destructive", title: "Server unreachable" });
      }
    } finally {
      setIsCasesLoading(false);
    }
  }, [user?.email, toast, isCasesLoading]);

  useEffect(() => {
    fetchCases();
    const pollInterval = setInterval(fetchCases, 10000); 
    return () => clearInterval(pollInterval);
  }, [fetchCases]);

  const previousThreeCases = useMemo(() => myCases.slice(0, 3), [myCases]);
  const reviewedThreeCases = useMemo(() => myCases.filter(c => c.status === "Reviewed").slice(0, 3), [myCases]);

  if (!user || user.role !== "non-hr-manager") {
    console.log("User not logged in or incorrect role, redirecting...");
  }

  const handleLogout = () => {
    logout();
    navigate("/");
  };

  const analyzeScenario = async () => {
    if (!scenario.trim()) return;

    if (!user) {
      toast({ variant: "destructive", title: "You are not logged in" });
      return;
    }

    setIsAnalyzing(true);
    setResult(null); 
    
    try {
      const analyzeResponse = await fetch(`${GRACE_API_URL}/api/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: scenario, top_k: 5 }),
      });

      if (!analyzeResponse.ok) {
        throw new Error("Failed to get analysis from LLM.");
      }

      const llmResult: LlmApiResponse = await analyzeResponse.json();

      // --- 4. USE THE UPDATED HELPER ---
      const flattenedCitations = flattenCitations(llmResult.filtered_citations);
      
      const realResult = {
        verdict: llmResult.label || "Uncertain",
        explanation: llmResult.Explanation || "No explanation provided.",
        citations: flattenedCitations, // Now an array of Citation objects
      };
      // --- END UPDATE ---

      setResult(realResult); // Show result in UI

      // The payload for /api/cases is now correct, as the backend
      // `citations: JSON` column will store our array of objects.
      const payload = {
        original_scenario: scenario,
        llm_initial_verdict: realResult.verdict,
        llm_explanation: realResult.explanation,
        citations: realResult.citations, // Pass the array of objects
        manager_email: user.email, 
      };

      const saveResponse = await fetch(`${GRACE_API_URL}/api/cases`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (saveResponse.ok) {
        const newCase = await saveResponse.json();
        setMyCases(prevCases => [
            {
                ...newCase,
                submission_timestamp: new Date(newCase.submission_timestamp),
                review_timestamp: newCase.review_timestamp ? new Date(newCase.review_timestamp) : null,
            },
            ...prevCases
        ]);
        
        if (newCase.llm_initial_verdict === "Uncertain") {
          toast({ title: "Case Escalated to HR" });
        } else {
          toast({ title: "Case Submitted" });
        }
      } else {
        throw new Error("Failed to save the case to the database.");
      }

    } catch (error: any) {
      console.error("Analysis failed:", error);
      toast({
          variant: "destructive",
          title: "Analysis Failed",
          description: error.message || "Please check the server.",
      });
    } finally {
      setIsAnalyzing(false);
    }
  };

  const getVerdictIcon = (verdict: CaseVerdict) => {
    switch (verdict) {
      case "Broken":
        return <AlertCircle className="w-5 h-5" />;
      case "Not Broken":
        return <CheckCircle className="w-5 h-5" />;
      case "Uncertain":
      default:
        return <HelpCircle className="w-5 h-5" />;
    }
  };

  const getVerdictColor = (verdict: CaseVerdict | string | undefined | null) => {
    switch (verdict) {
      case "Broken":
        return "bg-destructive text-destructive-foreground";
      case "Not Broken":
        return "bg-green-600 text-white";
      case "Uncertain":
        return "bg-yellow-600 text-white";
      default:
        return "bg-gray-500 text-white";
    }
  };

  const renderCaseList = (title: string, icon: React.ReactNode, cases: Case[], emptyText: string, renderItem: (c: Case) => React.ReactNode) => (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          {icon}
          {title}
        </CardTitle>
      </CardHeader>
      <CardContent>
        {isCasesLoading ? (
          <div className="flex justify-center items-center h-24">
            <Loader2 className="w-6 h-6 animate-spin text-muted-foreground" />
          </div>
        ) : cases.length === 0 ? (
          <p className="text-sm text-muted-foreground text-center py-4">{emptyText}</p>
        ) : (
          <div className="space-y-3">
            {cases.map(renderItem)}
          </div>
        )}
      </CardContent>
    </Card>
  );

  return (
    <div className="min-h-screen flex flex-col bg-cover bg-center bg-no-repeat relative overflow-y-scroll bg-fixed" style={{ backgroundImage: "url('/main-bg.png')" }}>
      <header className="relative h-28 bg-cover bg-center flex items-center justify-end px-8 shadow-md" style={{ backgroundImage: "url('/header-bg.png')" }}>
        <Button variant="ghost" onClick={handleLogout}>
          <LogOut className="w-4 h-4 mr-2" />
          Logout
        </Button>
      </header>

      <main className="container mx-auto px-4 py-8 max-w-7xl"> 
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-1 flex flex-col gap-6">
            {renderCaseList(
              "Recent Submissions",
              <ListChecks className="w-5 h-5" />,
              previousThreeCases,
              "You have not submitted any cases yet.",
              (c) => (
                <div
                  key={c.id}
                  className="p-3 rounded-lg border bg-card cursor-pointer transition-colors hover:bg-muted/50"
                  onClick={() => setViewingCase(c)}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium truncate">Case #{c.id.slice(-6)}</p>
                      <p className="text-xs text-muted-foreground flex items-center gap-1 mt-1">
                        <Clock className="w-3 h-3" />
                        {c.submission_timestamp.toLocaleDateString()}
                      </p>
                    </div>
                    <Badge className={getVerdictColor(c.llm_initial_verdict)}>
                      {c.llm_initial_verdict}
                    </Badge>
                  </div>
                </div>
              )
            )}

            {renderCaseList(
              "HR Reviewed Cases",
              <CheckSquare className="w-5 h-5" />,
              reviewedThreeCases, 
              "No cases have been reviewed by HR yet.",
              (c) => (
                <div
                  key={c.id}
                  className="p-3 rounded-lg border bg-card cursor-pointer transition-colors hover:bg-muted/50"
                  onClick={() => setViewingCase(c)}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium truncate">Case #{c.id.slice(-6)}</p>
                      <p className="text-xs text-muted-foreground flex items-center gap-1 mt-1">
                        <Clock className="w-3 h-3" />
                        {c.review_timestamp?.toLocaleDateString()} 
                      </p>
                    </div>
                    <Badge className={getVerdictColor(c.hr_final_verdict)}>{c.hr_final_verdict}
                    </Badge>
                  </div>
                  {c.hr_notes && (
                    <p className="text-xs text-muted-foreground mt-2 border-l-2 pl-2">
                      <strong>HR Note:</strong> {c.hr_notes}
                    </p>
                  )}
                </div>
              )
            )}
          </div>

          <div className="lg:col-span-2 flex flex-col gap-6">
            <Card>
              <CardHeader>
                <CardTitle>Describe Your Scenario</CardTitle>
                <CardDescription>
                  Enter detailed information about the workplace situation you need help assessing
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <Textarea
                  placeholder="Example: An employee has been consistently arriving 15-20 minutes late..."
                  className="min-h-[150px]"
                  value={scenario}
                  onChange={(e) => setScenario(e.target.value)}
                  disabled={isAnalyzing}
                />
                <Button 
                  onClick={analyzeScenario} 
                  disabled={isAnalyzing || !scenario.trim()}
                  className="w-full"
                >
                  {isAnalyzing ? (
                    <>
                      <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                      Analyzing...
                    </>
                  ) : "Analyze Scenario"}
                </Button>
              </CardContent>
            </Card>

            {result && (
              <Card className="animate-fade-in">
                <CardHeader>
                  <div className="flex items-center gap-3">
                    {getVerdictIcon(result.verdict)}
                    <div className="flex-1">
                      <CardTitle>Analysis Result</CardTitle>
                    </div>
                    <Badge className={getVerdictColor(result.verdict)}>
                      {result.verdict}
                    </Badge>
                  </div>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div>
                    <h3 className="font-semibold mb-2">Explanation</h3>
                    <p className="text-muted-foreground">{result.explanation}</p>
                  </div>
                  
                  {/* --- 5. UPDATE RESULT CARD UI --- */}
                  <div>
                    <h3 className="font-semibold mb-2">Relevant Citations</h3>
                    <ul className="space-y-3">
                      {result.citations.map((citation, index) => (
                        <li key={index} className="text-sm text-muted-foreground pl-4 border-l-2 border-primary">
                          <strong>{citation.category}: {citation.source_file} (Page: {citation.page_number || 'N/A'})</strong>
                          <blockquote className="mt-1 pl-2 border-l-2 border-gray-300 dark:border-gray-700 italic">
                            "{citation.content}"
                          </blockquote>
                        </li>
                      ))}
                    </ul>
                  </div>
                  {/* --- END UPDATE --- */}

                  {result.verdict === "Uncertain" && (
                    <div className="bg-yellow-50 dark:bg-yellow-950 border border-yellow-200 dark:border-yellow-800 rounded-lg p-4">
                      <p className="text-sm text-yellow-900 dark:text-yellow-100">
                        <strong>Note:</strong> This case has been automatically escalated to HR for review.
                      </p>
                    </div>
                  )}
                </CardContent>
              </Card>
            )}
          </div>
        </div>

        <Dialog open={!!viewingCase} onOpenChange={(isOpen) => !isOpen && setViewingCase(null)}>
          <DialogContent className="max-w-2xl">
            {viewingCase && (
              <>
                <DialogHeader>
                  <DialogTitle>Case #{viewingCase.id.slice(-6)}</DialogTitle>
                  <DialogDescription>
                    Submitted on {viewingCase.submission_timestamp.toLocaleString()}
                  </DialogDescription>
                </DialogHeader>
                <div className="space-y-4 max-h-[70vh] overflow-y-auto pr-6">
                  <div>
                    <h3 className="font-semibold mb-2">Original Scenario</h3>
                    <p className="text-sm text-muted-foreground bg-muted p-3 rounded-lg">
                      {viewingCase.original_scenario}
                    </p>
                  </div>
                  
                  <div>
                    <h3 className="font-semibold mb-2">AI Analysis</h3>
                    <Badge className={getVerdictColor(viewingCase.llm_initial_verdict)}>
                      {viewingCase.llm_initial_verdict}
                    </Badge>
                    <p className="text-sm text-muted-foreground mt-2">
                      {viewingCase.llm_explanation}
                    </p>
                  </div>

                  {viewingCase.status === "Reviewed" && (
                    <div className="border-t pt-4">
                      <h3 className="font-semibold mb-2 text-primary">HR Final Determination</h3>
                      <Badge className={getVerdictColor(viewingCase.hr_final_verdict)}>
                        {viewingCase.hr_final_verdict}
                      </Badge>
                      <p className="text-sm text-muted-foreground mt-2">
                        <strong>Notes:</strong> {viewingCase.hr_notes || "No notes provided."}
                      </p>
                      <p className="text-xs text-muted-foreground mt-1">
                        Reviewed on {viewingCase.review_timestamp?.toLocaleString()}
                      </p>
                    </div>
                  )}

                  {/* --- 6. UPDATE DIALOG UI --- */}
                  <div>
                    <h3 className="font-semibold mb-2">Relevant Citations</h3>
                    <ul className="space-y-3">
                      {/* We can now map over the objects */}
                      {viewingCase.citations.map((citation, index) => (
                        <li key={index} className="text-sm text-muted-foreground pl-4 border-l-2 border-primary">
                          <strong>{citation.category}: {citation.source_file} (Page: {citation.page_number || 'N/A'})</strong>
                          <blockquote className="mt-1 pl-2 border-l-2 border-gray-300 dark:border-gray-700 italic">
                            "{citation.content}"
                          </blockquote>
                        </li>
                      ))}
                    </ul>
                  </div>
                  {/* --- END UPDATE --- */}
                </div>
                <DialogFooter>
                  <DialogClose asChild>
                    <Button variant="outline">Close</Button>
                  </DialogClose>
                </DialogFooter>
              </>
            )}
          </DialogContent>
        </Dialog>
      </main>
    </div>
  );
};

export default Chatbot;