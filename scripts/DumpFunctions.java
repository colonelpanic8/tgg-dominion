import java.nio.file.Files;
import java.nio.file.Path;
import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;

public class DumpFunctions extends GhidraScript {
    public void run() throws Exception {
        String[] args = getScriptArgs();
        Path directory = Path.of(args[0]);
        DecompInterface decompiler = new DecompInterface();
        try {
            decompiler.openProgram(currentProgram);
            for (int i = 1; i < args.length; i++) {
                String selector = args[i];
                var functions = currentProgram.getFunctionManager().getFunctions(true);
                while (functions.hasNext()) {
                    Function function = functions.next();
                    String address = function.getEntryPoint().toString();
                    if (!function.getName().equals(selector) && !address.equals(selector)) {
                        continue;
                    }
                    DecompileResults result = decompiler.decompileFunction(function, 90, monitor);
                    if (result.decompileCompleted()) {
                        Path output = directory.resolve(function.getName() + "-" + address + ".c");
                        Files.writeString(output, result.getDecompiledFunction().getC());
                        println(output.toString());
                    } else {
                        printerr(function.getName() + ": " + result.getErrorMessage());
                    }
                }
            }
        } finally {
            decompiler.dispose();
        }
    }
}
