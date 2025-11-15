import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { getCurrentUser, logout } from "@/lib/storage";
import { Case, CaseVerdict, Citation } from "@/types/case";
import { LogOut, Clock, AlertCircle } from "lucide-react";
import { useToast } from "@/hooks/use-toast";

const GRACE_API_URL = import.meta.env.VITE_GRACE_API_URL;
const HRDashboard = () => {
  const [cases, setCases] = useState<Case[]>([]);
  const [selectedCase, setSelectedCase] = useState<Case | null>(null);
  const [finalVerdict, setFinalVerdict] = useState<CaseVerdict>("Broken");
  const [hrNotes, setHrNotes] = useState("");
  const navigate = useNavigate();
  const { toast } = useToast();
  const user = getCurrentUser();

  useEffect(() => {
    if (!user || user.role !== "hr-manager") {
      navigate("/");
      return;
    }
    loadCases();
  }, [user, navigate]);

  const loadCases = async () => {
    try {
      const params = new URLSearchParams({ status: "Uncertain" });
      const response = await fetch(`${GRACE_API_URL}/api/cases?${params.toString()}`);
      
      if (response.ok) {
        const data: Case[] = await response.json();
        
        const formattedData = data.map(c => ({
          ...c,
          submission_timestamp: new Date(c.submission_timestamp),
          review_timestamp: c.review_timestamp ? new Date(c.review_timestamp) : null,
          citations: Array.isArray(c.citations) ? c.citations : [], 
        }));
        setCases(formattedData);
      } else {
        toast({
          variant: "destructive",
          title: "Failed to load pending cases",
        });
      }
    } catch (error) {
      toast({
        variant: "destructive",
        title: "Server unreachable",
        description: "Could not connect to the backend server.",
      });
    }
  };

  const handleLogout = () => {
    logout();
    navigate("/");
  };

  const handleSubmitReview = async () => {
    if (!selectedCase || !hrNotes.trim()) {
      toast({
        variant: "destructive",
        title: "Missing Information",
        description: "Please provide your notes before submitting the review.",
      });
      return;
    }

    try {
      const payload = {
        hr_final_verdict: finalVerdict,
        hr_notes: hrNotes,
      };

      const response = await fetch(`${GRACE_API_URL}/api/cases/${selectedCase.id}/review`, {
        method: "PUT",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        toast({
          variant: "destructive",
          title: "Failed to submit review",
          description: "The server returned an error.",
        });
        return; 
      }

      toast({
        title: "Review Submitted",
        description: "The case has been reviewed and the manager notified.",
      });
      
      loadCases(); // Refresh list of pending cases
      setSelectedCase(null);
      setHrNotes("");

    } catch (error) {
      toast({
          variant: "destructive",
          title: "Notification Service Unreachable",
          description: "Check your connection or if the backend server is running."
        });
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-cover bg-center bg-no-repeat relative overflow-y-scroll bg-fixed" style={{ backgroundImage: "url('/main-bg.png')" }}>
      <header className="relative h-28 bg-cover bg-center flex items-center justify-end px-8 shadow-md" style={{ backgroundImage: "url('/header-bg.png')" }}>
        <Button variant="ghost" onClick={handleLogout}>
          <LogOut className="w-4 h-4 mr-2" />
          Logout
        </Button>
      </header>

      <main className="container mx-auto px-4 py-8">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Case List */}
          <div className="lg:col-span-1">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <AlertCircle className="w-5 h-5" />
                  Pending Reviews
                </CardTitle>
                <CardDescription>
                  {cases.length} case{cases.length !== 1 ? "s" : ""} awaiting HR review
                </CardDescription>
              </CardHeader>
              <CardContent>
                {cases.length === 0 ? (
                  <p className="text-sm text-muted-foreground text-center py-8">
                    No pending cases
                  </p>
                ) : (
                  <div className="space-y-2">
                    {cases.map((c) => (
                      <button
                        key={c.id}
                        onClick={() => {
                          setSelectedCase(c);
                          setHrNotes("");
                        }}
                        className={`w-full text-left p-3 rounded-lg border transition-colors ${
                          selectedCase?.id === c.id
                            ? "bg-primary/10 border-primary"
                            : "bg-card border-border hover:bg-muted"
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex-1 min-w-0">
                            <p className="text-sm font-medium truncate">
                              Case #{c.id.slice(-6)}
                            </p>
                            <p className="text-xs text-muted-foreground flex items-center gap-1 mt-1">
                              <Clock className="w-3 h-3" />
                              {c.submission_timestamp.toLocaleDateString()}
                            </p>
                          </div>
                          <Badge variant="secondary" className="bg-yellow-100 text-yellow-900 dark:bg-yellow-900 dark:text-yellow-100">
                            Uncertain
                          </Badge>
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          {/* Case Review Panel */}
          <div className="lg:col-span-2">
            {selectedCase ? (
              <div className="space-y-6 animate-fade-in">
                <Card>
                  <CardHeader>
                    <CardTitle>Case Details</CardTitle>
                    <CardDescription>
                      Case #{selectedCase.id.slice(-6)} • Submitted{" "}
                      {selectedCase.submission_timestamp.toLocaleString()}
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <div>
                      <h3 className="font-semibold mb-2">Original Scenario</h3>
                      <p className="text-muted-foreground text-sm bg-muted p-4 rounded-lg">
                        {selectedCase.original_scenario}
                      </p>
                    </div>
                    
                    <div>
                      <h3 className="font-semibold mb-2">AI Analysis</h3>
                      <p className="text-muted-foreground text-sm">
                        {selectedCase.llm_explanation}
                      </p>
                    </div>

                    <div>
                      <h3 className="font-semibold mb-2">Citations</h3>
                      <ul className="space-y-3">
                        {selectedCase.citations.map((citation: Citation, index) => (
                          <li
                            key={index}
                            className="text-sm text-muted-foreground pl-4 border-l-2 border-primary"
                          >
                            <strong>{citation.category}: {citation.source_file} (Page: {citation.page_number || 'N/A'})</strong>
                            <blockquote className="mt-1 pl-2 border-l-2 border-gray-300 dark:border-gray-700 italic">
                              "{citation.content}"
                            </blockquote>
                          </li>
                        ))}
                      </ul>
                    </div>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader>
                    <CardTitle>HR Final Determination</CardTitle>
                    <CardDescription>
                      Provide your expert review to resolve this case
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <div className="space-y-2">
                      <Label htmlFor="verdict">Final Verdict</Label>
                      <Select value={finalVerdict} onValueChange={(v: any) => setFinalVerdict(v)}>
                        <SelectTrigger id="verdict">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="Broken">Broken</SelectItem>
                          <SelectItem value="Not Broken">Not Broken</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>

                    <div className="space-y-2">
                      <Label htmlFor="notes">HR Notes & Reasoning</Label>
                      <Textarea
                        id="notes"
                        placeholder="Provide detailed reasoning for your decision, including specific policy references and context that led to this determination..."
                        className="min-h-[150px]"
                        value={hrNotes}
                        onChange={(e) => setHrNotes(e.target.value)}
                      />
                    </div>

                    <Button onClick={handleSubmitReview} className="w-full">
                      Submit Final Decision
                    </Button>
                  </CardContent>
                </Card>
              </div>
            ) : (
              <Card>
                <CardContent className="py-16">
                  <div className="text-center text-muted-foreground">
                    <AlertCircle className="w-12 h-12 mx-auto mb-4 opacity-20" />
                    <p>Select a case from the list to review</p>
                  </div>
                </CardContent>
              </Card>
            )}
          </div>
        </div>
      </main>
    </div>
  );
};

export default HRDashboard;