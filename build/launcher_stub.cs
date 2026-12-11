using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

// 版本资源：文件属性里显示公司与产品信息，避免“无签名、无版本、无描述”的可执行文件特征
[assembly: AssemblyTitle("证件照工具")]
[assembly: AssemblyDescription("证件照批量处理工具启动入口")]
[assembly: AssemblyProduct("证件照工具")]
[assembly: AssemblyCompany("HivisionIDPhotos fork contributors")]
[assembly: AssemblyCopyright("Copyright © 2026 HivisionIDPhotos fork contributors")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

// 证件照工具.exe —— 极薄入口壳
// 只做一件事：把同目录的 python\pythonw.exe + apps\launcher.py 拉起来，然后自己退出。
// 好处：没有 PyInstaller onefile 解包（每次启动省 2.5~3.5 秒），
// 也不会出现任何控制台/解包窗口；界面仍由 apps\launcher.py（Tk）负责。
static class Program
{
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    static extern int MessageBoxW(IntPtr hWnd, string text, string caption, uint type);

    const uint MB_OK = 0x0;
    const uint MB_ICONERROR = 0x10;

    static void Fail(string text)
    {
        MessageBoxW(IntPtr.Zero, text, "证件照工具", MB_OK | MB_ICONERROR);
    }

    [STAThread]
    static int Main(string[] args)
    {
        string dir = Path.GetDirectoryName(Process.GetCurrentProcess().MainModule.FileName);
        string pyw = Path.Combine(dir, Path.Combine("python", "pythonw.exe"));
        string script = Path.Combine(dir, Path.Combine("apps", "launcher.py"));

        if (!File.Exists(pyw) || !File.Exists(script))
        {
            Fail("找不到程序文件：\n" + (File.Exists(pyw) ? script : pyw) +
                 "\n\n请确认 证件照工具.exe 与 python、apps 两个文件夹放在一起。");
            return 1;
        }

        ProcessStartInfo psi = new ProcessStartInfo();
        psi.FileName = pyw;
        psi.Arguments = "\"" + script + "\"";
        if (args != null)
        {
            foreach (string a in args)
            {
                // 转义参数中的双引号和反斜杠，防止命令注入
                string escaped = a.Replace("\\", "\\\\").Replace("\"", "\\\"");
                psi.Arguments += " \"" + escaped + "\"";
            }
        }
        psi.WorkingDirectory = dir;
        psi.UseShellExecute = false;   // 不经 ShellExecute，避免任何额外窗口
        psi.CreateNoWindow = true;     // 不创建控制台

        try
        {
            Process.Start(psi);
        }
        catch (Exception ex)
        {
            Fail("启动失败：\n" + ex.Message);
            return 1;
        }
        return 0;
    }
}
