/**
 * Mod AI Platform - Desktop Client
 * Electron Main Process
 * 
 * Features:
 * - Transparent, frameless window
 * - Click-through on transparent areas
 * - IPC communication with renderer
 * - Status monitoring
 */

const { app, BrowserWindow, ipcMain, screen, shell, dialog } = require('electron');
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');

// Disable GPU cache
app.commandLine.appendSwitch('disable-gpu-cache');

// Global references
let mainWindow = null;
let statusDock = null;
let petWindow = null;

// Application state
const appState = {
  isOnline: false,
  isProcessing: false,
  processingInfo: null,
  currentTask: null,
  agentStatus: {},
  lastUpdate: null,
  config: {}
};

// ============================================================
//  Configuration
// ============================================================

function getConfigPath() {
  return path.join(app.getPath('userData'), 'config.json');
}

function loadConfig() {
  const configPath = getConfigPath();
  try {
    if (fs.existsSync(configPath)) {
      const data = fs.readFileSync(configPath, 'utf8');
      appState.config = JSON.parse(data);
    }
  } catch (err) {
    console.error('Failed to load config:', err);
  }
  return appState.config;
}

function saveConfig() {
  const configPath = getConfigPath();
  try {
    fs.writeFileSync(configPath, JSON.stringify(appState.config, null, 2));
  } catch (err) {
    console.error('Failed to save config:', err);
  }
}

// ============================================================
//  Hermes Integration
// ============================================================

function getHermesHome() {
  return process.env.HERMES_HOME || path.join(process.env.USERPROFILE || process.env.HOME, '.hermes');
}

function getGatewayStatePath() {
  return path.join(getHermesHome(), 'gateway_state.json');
}

function getLiveStatusPath() {
  return path.join(getHermesHome(), 'live_status.json');
}

function readGatewayState() {
  try {
    const statePath = getGatewayStatePath();
    if (fs.existsSync(statePath)) {
      return JSON.parse(fs.readFileSync(statePath, 'utf8'));
    }
  } catch (err) {}
  return null;
}

function readLiveStatus() {
  try {
    const statusPath = getLiveStatusPath();
    if (fs.existsSync(statusPath)) {
      const data = JSON.parse(fs.readFileSync(statusPath, 'utf8'));
      if (data.timestamp && (Date.now() / 1000 - data.timestamp) < 5) {
        return data;
      }
    }
  } catch (err) {}
  return null;
}

function isGatewayAlive() {
  try {
    const state = readGatewayState();
    if (state && state.pid) {
      try {
        process.kill(state.pid, 0);
        return true;
      } catch (e) {
        return false;
      }
    }
  } catch (err) {}
  return false;
}

function updateStatus() {
  const state = readGatewayState();
  const alive = isGatewayAlive();
  const liveStatus = readLiveStatus();
  
  if (state) {
    const isRunning = state.gateway_state === 'running' && alive;
    const hasConnected = Object.values(state.platforms || {}).some(p => p.state === 'connected');
    
    appState.isOnline = isRunning && hasConnected;
    appState.lastUpdate = new Date().toISOString();
    
    if (liveStatus && liveStatus.active) {
      appState.isProcessing = true;
      appState.processingInfo = {
        action: liveStatus.message || 'processing',
        time: liveStatus.elapsed ? liveStatus.elapsed.toString() : ''
      };
    } else {
      appState.isProcessing = false;
      appState.processingInfo = null;
    }
    
    // Notify renderer
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.webContents.send('status-update', appState);
    }
    if (statusDock && !statusDock.isDestroyed()) {
      statusDock.webContents.send('status-update', appState);
    }
  }
}

// ============================================================
//  Main Window
// ============================================================

function createMainWindow() {
  const { width, height } = screen.getPrimaryDisplay().workAreaSize;
  
  mainWindow = new BrowserWindow({
    width: 900,
    height: 600,
    x: Math.round((width - 900) / 2),
    y: Math.round((height - 600) / 2),
    frame: false,
    transparent: false,
    backgroundColor: '#1a1a2e',
    alwaysOnTop: false,
    resizable: true,
    skipTaskbar: false,
    hasShadow: true,
    webPreferences: {
      nodeIntegration: true,
      contextIsolation: false
    }
  });
  
  mainWindow.loadFile('src/index.html');
  
  mainWindow.on('closed', () => {
    mainWindow = null;
  });
  
  return mainWindow;
}

// ============================================================
//  Status Dock (Dynamic Island)
// ============================================================

function createStatusDock() {
  const { width } = screen.getPrimaryDisplay().workAreaSize;
  
  statusDock = new BrowserWindow({
    width: 520,
    height: 80,
    x: width - 540,
    y: 20,
    frame: false,
    transparent: true,
    alwaysOnTop: true,
    resizable: false,
    skipTaskbar: true,
    hasShadow: false,
    webPreferences: {
      nodeIntegration: true,
      contextIsolation: false
    }
  });
  
  statusDock.loadFile('src/dock.html');
  
  // Click-through on transparent areas
  statusDock.setIgnoreMouseEvents(true, { forward: true });
  
  ipcMain.on('set-ignore-mouse', (event, ignore) => {
    if (statusDock && !statusDock.isDestroyed()) {
      statusDock.setIgnoreMouseEvents(ignore, { forward: true });
    }
  });
  
  statusDock.on('closed', () => {
    statusDock = null;
  });
  
  return statusDock;
}

// ============================================================
//  Pet Window
// ============================================================

function createPetWindow() {
  const { width, height } = screen.getPrimaryDisplay().workAreaSize;
  
  petWindow = new BrowserWindow({
    width: 200,
    height: 200,
    x: width - 250,
    y: height - 250,
    frame: false,
    transparent: true,
    alwaysOnTop: true,
    resizable: false,
    skipTaskbar: true,
    hasShadow: false,
    webPreferences: {
      nodeIntegration: true,
      contextIsolation: false
    }
  });
  
  petWindow.loadFile('src/pet.html');
  
  // Click-through on transparent areas
  petWindow.setIgnoreMouseEvents(true, { forward: true });
  
  ipcMain.on('set-pet-ignore-mouse', (event, ignore) => {
    if (petWindow && !petWindow.isDestroyed()) {
      petWindow.setIgnoreMouseEvents(ignore, { forward: true });
    }
  });
  
  petWindow.on('closed', () => {
    petWindow = null;
  });
  
  return petWindow;
}

// ============================================================
//  IPC Handlers
// ============================================================

// Status
ipcMain.handle('get-status', () => appState);

// Window controls
ipcMain.on('minimize-window', (event) => {
  const win = BrowserWindow.fromWebContents(event.sender);
  if (win) win.minimize();
});

ipcMain.on('maximize-window', (event) => {
  const win = BrowserWindow.fromWebContents(event.sender);
  if (win) {
    if (win.isMaximized()) {
      win.unmaximize();
    } else {
      win.maximize();
    }
  }
});

ipcMain.on('close-window', (event) => {
  const win = BrowserWindow.fromWebContents(event.sender);
  if (win) win.close();
});

// Drag support
let dragState = null;

ipcMain.on('start-drag', (event, cursorScreenX, cursorScreenY) => {
  const win = BrowserWindow.fromWebContents(event.sender);
  if (!win || win.isDestroyed()) return;
  
  const bounds = win.getBounds();
  
  dragState = {
    windowId: win.id,
    offsetX: cursorScreenX - bounds.x,
    offsetY: cursorScreenY - bounds.y,
    width: bounds.width,
    height: bounds.height
  };
});

ipcMain.on('move-window', (event, cursorScreenX, cursorScreenY) => {
  if (!dragState) return;
  
  const win = BrowserWindow.fromId(dragState.windowId);
  if (!win || win.isDestroyed()) return;
  
  const newX = Math.round(cursorScreenX - dragState.offsetX);
  const newY = Math.round(cursorScreenY - dragState.offsetY);
  
  try {
    win.setBounds({
      x: newX,
      y: newY,
      width: dragState.width,
      height: dragState.height
    });
  } catch (e) {}
});

ipcMain.on('stop-drag', () => {
  dragState = null;
});

// File operations
ipcMain.handle('select-file', async (event, options) => {
  const win = BrowserWindow.fromWebContents(event.sender);
  const result = await dialog.showOpenDialog(win, {
    properties: ['openFile'],
    filters: options?.filters || []
  });
  return result.filePaths[0] || null;
});

ipcMain.handle('select-directory', async (event) => {
  const win = BrowserWindow.fromWebContents(event.sender);
  const result = await dialog.showOpenDialog(win, {
    properties: ['openDirectory']
  });
  return result.filePaths[0] || null;
});

// External links
ipcMain.on('open-external', (event, url) => {
  shell.openExternal(url);
});

// ============================================================
//  Application Lifecycle
// ============================================================

app.whenReady().then(() => {
  loadConfig();
  
  createMainWindow();
  createStatusDock();
  createPetWindow();
  
  // Start status polling
  updateStatus();
  setInterval(updateStatus, 500);
  
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createMainWindow();
    }
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

// ============================================================
//  Export for testing
// ============================================================

module.exports = {
  appState,
  loadConfig,
  saveConfig,
  readGatewayState,
  readLiveStatus,
  isGatewayAlive
};
