import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { login } from "@/lib/storage";
import { useToast } from "@/hooks/use-toast";

const Login = () => {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const navigate = useNavigate();
  const { toast } = useToast();

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsLoading(true);

    const user = login(email, password);

    if (user) {
      toast({
        title: "Welcome to GRACE",
        description: `Logged in as ${
          user.role === "hr-manager" ? "HR Manager" : "Manager"
        }`,
      });
      navigate(user.role === "hr-manager" ? "/hr-dashboard" : "/chatbot");
    } else {
      toast({
        variant: "destructive",
        title: "Login failed",
        description: "Invalid email or password",
      });
    }

    setIsLoading(false);
  };

  return (
    <div
      className="min-h-screen flex items-center justify-center pl-20 pr-8 bg-cover bg-center bg-no-repeat relative"
      style={{
        backgroundImage:
          "url('/grace-bg.png')",
      }}
    >
      <Card className="w-full max-w-lg relative z-10 bg-[hsl(var(--))] shadow-2xl animate-fade-in p-4">
        <CardHeader className="space-y-4 text-center">
          <div className="mx-auto w-24 h-24 bg-[hsl(var(--logo))]  rounded-full flex items-center justify-center neu-shadow">
            <img
              src="/logo-grace.png" 
              alt="GRACE Logo"
              className="mx-auto w-32 h-32 object-contain rounded-lg"
            />
          </div>
          <CardTitle className="text-4xl font-bold text-logo">GRACE</CardTitle>
          <CardDescription className="text-small">
            Guidance & Review for Adherence to Compliance Excellence
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form onSubmit={handleLogin} className="space-y-5">
            <div className="space-y-2">
              <Label htmlFor="email">Email</Label>
              <Input
                id="email"
                type="email"
                placeholder="manager@company.com"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="password">Password</Label>
              <Input
                id="password"
                type="password"
                placeholder="Enter password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
              />
            </div>
            <Button type="submit" className="w-full" disabled={isLoading}>
              {isLoading ? "Signing in..." : "Sign In"}
            </Button>
            <p className="text-sm text-muted-foreground text-center mt-4">
              Demo credentials: Use password "demo123" with either email
            </p>
          </form>
        </CardContent>
      </Card>
    </div>
  );
};

export default Login;
