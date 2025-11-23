# MAML-PINN

## Copying the LOBO baseline script

The updated LOBO baseline script lives at `lobo_baselines_v2.py` in the
repository root. To copy it elsewhere (for example, to another project or a
local experiments directory), you can run one of the following commands from
the repository root:

```bash
# Copy to a sibling directory
cp lobo_baselines_v2.py ../lobo_baselines_v2.py

# Copy into a specific folder
cp lobo_baselines_v2.py /path/to/your/target/folder/

# Copy to the clipboard on macOS (requires pbcopy)
pbcopy < lobo_baselines_v2.py
```

On Windows PowerShell, use:

```powershell
Copy-Item lobo_baselines_v2.py -Destination "C:\\path\\to\\your\\target"
```

After copying, you can open the new file with your preferred editor (such as
VS Code, Notepad++, or Vim) to confirm that the content matches the original
script.