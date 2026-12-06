import * as vscode from 'vscode';
import * as path from 'path';

const PROVIDER_ID = 'music-radio';
const MCP_SERVER_VERSION = '0.6.0';

/**
 * Registers the "Music Radio" MCP server definition provider.
 *
 * This makes a standard stdio MCP server (mcp/server.js, bundled with the
 * extension) available to Copilot and other MCP clients. The server bridges to
 * the extension's local HTTP audio server, so any MCP client can control
 * playback and query the music library.
 */
export function registerMcpProvider(context: vscode.ExtensionContext): vscode.Disposable {
    const provider: vscode.McpServerDefinitionProvider = {
        provideMcpServerDefinitions: () => {
            const serverScript = vscode.Uri.joinPath(context.extensionUri, 'mcp', 'server.js');
            return [
                new vscode.McpStdioServerDefinition(
                    'Music Radio',
                    process.execPath,
                    [serverScript.fsPath],
                    {},
                    MCP_SERVER_VERSION,
                ),
            ];
        },
    };

    return vscode.lm.registerMcpServerDefinitionProvider(PROVIDER_ID, provider);
}
