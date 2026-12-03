import ghidra.app.script.GhidraScript;

public class Callers extends GhidraScript {
    public void run() throws Exception {
        for (String address : getScriptArgs()) {
            for (var reference : getReferencesTo(toAddr(address))) {
                var caller = getFunctionContaining(reference.getFromAddress());
                println(reference + " " + caller);
            }
        }
    }
}
