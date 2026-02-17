import { Page } from 'playwright';

export type StealthOptions = {
  userAgent?: string;
  platform?: string;
  hardwareConcurrency?: number;
  deviceMemory?: number;
  maxTouchPoints?: number;
  vendor?: string;
  renderer?: string;
};

// Realistic WebGL vendor/renderer combinations
const WEBGL_CONFIGS = [
  { vendor: 'Intel Inc.', renderer: 'Intel(R) Iris(R) Plus Graphics 640' },
  { vendor: 'Intel Inc.', renderer: 'Intel(R) UHD Graphics 630' },
  { vendor: 'Apple Inc.', renderer: 'Apple M1' },
  { vendor: 'Apple Inc.', renderer: 'Apple M2' },
  { vendor: 'NVIDIA Corporation', renderer: 'NVIDIA GeForce GTX 1080' },
  { vendor: 'NVIDIA Corporation', renderer: 'NVIDIA GeForce RTX 3080' },
  { vendor: 'AMD', renderer: 'AMD Radeon Pro 5500M' },
];

// Realistic screen resolutions
const SCREEN_RESOLUTIONS = [
  { width: 1920, height: 1080 },
  { width: 2560, height: 1440 },
  { width: 1440, height: 900 },
  { width: 1680, height: 1050 },
  { width: 3840, height: 2160 },
];

/**
 * Applies comprehensive stealth scripts to a Playwright page to evade bot detection.
 * Uses realistic mocks based on actual browser fingerprints.
 */
export async function applyStealthScripts(page: Page, options: StealthOptions = {}) {
  // Pick consistent random values for this session
  const webglConfig = WEBGL_CONFIGS[Math.floor(Math.random() * WEBGL_CONFIGS.length)];
  const screenRes = SCREEN_RESOLUTIONS[Math.floor(Math.random() * SCREEN_RESOLUTIONS.length)];
  
  await page.addInitScript(
    ({
      userAgent,
      platform,
      hardwareConcurrency,
      deviceMemory,
      maxTouchPoints,
      vendor,
      renderer,
      screenWidth,
      screenHeight,
    }) => {
      // === Navigator Overrides ===
      
      // Override navigator.webdriver - most critical
      Object.defineProperty(navigator, 'webdriver', {
        get: () => undefined,
        configurable: true,
      });
      
      // Also delete it from the prototype
      delete (Object.getPrototypeOf(navigator) as any).webdriver;

      if (userAgent) {
        Object.defineProperty(navigator, 'userAgent', { 
          get: () => userAgent,
          configurable: true,
        });
        Object.defineProperty(navigator, 'appVersion', { 
          get: () => userAgent.replace('Mozilla/', ''),
          configurable: true,
        });
      }

      // === Chrome Object Mock ===
      if (!(window as any).chrome) {
        (window as any).chrome = {
          runtime: {
            onConnect: { addListener: () => {}, removeListener: () => {} },
            onMessage: { addListener: () => {}, removeListener: () => {} },
            connect: () => ({ onDisconnect: { addListener: () => {} }, onMessage: { addListener: () => {} } }),
            sendMessage: () => {},
          },
          loadTimes: function() {
            return {
              commitLoadTime: Date.now() / 1000 - Math.random() * 0.5,
              connectionInfo: 'http/1.1',
              finishDocumentLoadTime: Date.now() / 1000 - Math.random() * 0.3,
              finishLoadTime: Date.now() / 1000 - Math.random() * 0.1,
              firstPaintAfterLoadTime: 0,
              firstPaintTime: Date.now() / 1000 - Math.random() * 0.4,
              navigationType: 'Other',
              npnNegotiatedProtocol: 'unknown',
              requestTime: Date.now() / 1000 - Math.random() * 0.6,
              startLoadTime: Date.now() / 1000 - Math.random() * 0.5,
              wasAlternateProtocolAvailable: false,
              wasFetchedViaSpdy: false,
              wasNpnNegotiated: false,
            };
          },
          csi: function() {
            return {
              onloadT: Date.now(),
              pageT: Date.now() - Math.floor(Math.random() * 1000),
              startE: Date.now() - Math.floor(Math.random() * 2000),
              tran: 15,
            };
          },
          app: {
            isInstalled: false,
            InstallState: {
              DISABLED: 'disabled',
              INSTALLED: 'installed',
              NOT_INSTALLED: 'not_installed',
            },
            RunningState: {
              CANNOT_RUN: 'cannot_run',
              READY_TO_RUN: 'ready_to_run',
              RUNNING: 'running',
            },
            getDetails: () => null,
            getIsInstalled: () => false,
          },
        };
      }

      // === Plugins Mock ===
      const makePluginArray = () => {
        const ChromePDFPlugin = {
          0: {
            type: 'application/x-google-chrome-pdf',
            suffixes: 'pdf',
            description: 'Portable Document Format',
            enabledPlugin: null as any,
          },
          description: 'Portable Document Format',
          filename: 'internal-pdf-viewer',
          length: 1,
          name: 'Chrome PDF Plugin',
          item: (index: number) => index === 0 ? ChromePDFPlugin[0] : null,
          namedItem: (name: string) => name === 'application/x-google-chrome-pdf' ? ChromePDFPlugin[0] : null,
        };
        
        const ChromePDFViewer = {
          0: {
            type: 'application/pdf',
            suffixes: 'pdf',
            description: '',
            enabledPlugin: null as any,
          },
          description: '',
          filename: 'mhjfbmdgcfjbbpaeojofohoefgiehjai',
          length: 1,
          name: 'Chrome PDF Viewer',
          item: (index: number) => index === 0 ? ChromePDFViewer[0] : null,
          namedItem: (name: string) => name === 'application/pdf' ? ChromePDFViewer[0] : null,
        };
        
        const NativeClient = {
          0: {
            type: 'application/x-nacl',
            suffixes: '',
            description: 'Native Client Executable',
            enabledPlugin: null as any,
          },
          1: {
            type: 'application/x-pnacl',
            suffixes: '',
            description: 'Portable Native Client Executable',
            enabledPlugin: null as any,
          },
          description: '',
          filename: 'internal-nacl-plugin',
          length: 2,
          name: 'Native Client',
          item: (index: number) => [NativeClient[0], NativeClient[1]][index] || null,
          namedItem: (name: string) => {
            if (name === 'application/x-nacl') return NativeClient[0];
            if (name === 'application/x-pnacl') return NativeClient[1];
            return null;
          },
        };

        const plugins = [ChromePDFPlugin, ChromePDFViewer, NativeClient];
        const pluginArray = Object.assign(plugins, {
          item: (index: number) => plugins[index] || null,
          namedItem: (name: string) => plugins.find(p => p.name === name) || null,
          refresh: () => {},
        });
        
        return pluginArray;
      };

      Object.defineProperty(navigator, 'plugins', {
        get: makePluginArray,
        configurable: true,
      });

      // === Mime Types Mock ===
      const makeMimeTypeArray = () => {
        const mimeTypes = [
          { type: 'application/pdf', suffixes: 'pdf', description: '' },
          { type: 'application/x-google-chrome-pdf', suffixes: 'pdf', description: 'Portable Document Format' },
          { type: 'application/x-nacl', suffixes: '', description: 'Native Client Executable' },
          { type: 'application/x-pnacl', suffixes: '', description: 'Portable Native Client Executable' },
        ];
        
        return Object.assign(mimeTypes, {
          item: (index: number) => mimeTypes[index] || null,
          namedItem: (name: string) => mimeTypes.find(m => m.type === name) || null,
        });
      };

      Object.defineProperty(navigator, 'mimeTypes', {
        get: makeMimeTypeArray,
        configurable: true,
      });

      // === Languages Mock ===
      Object.defineProperty(navigator, 'languages', {
        get: () => ['en-US', 'en'],
        configurable: true,
      });
      
      Object.defineProperty(navigator, 'language', {
        get: () => 'en-US',
        configurable: true,
      });

      // === Hardware Properties ===
      Object.defineProperty(navigator, 'platform', {
        get: () => platform || 'MacIntel',
        configurable: true,
      });
      
      Object.defineProperty(navigator, 'hardwareConcurrency', {
        get: () => hardwareConcurrency || 8,
        configurable: true,
      });
      
      Object.defineProperty(navigator, 'deviceMemory', {
        get: () => deviceMemory || 8,
        configurable: true,
      });
      
      Object.defineProperty(navigator, 'maxTouchPoints', {
        get: () => typeof maxTouchPoints === 'number' ? maxTouchPoints : 0,
        configurable: true,
      });

      // === Vendor Mock ===
      Object.defineProperty(navigator, 'vendor', {
        get: () => 'Google Inc.',
        configurable: true,
      });

      // === Product Mock ===
      Object.defineProperty(navigator, 'product', {
        get: () => 'Gecko',
        configurable: true,
      });

      Object.defineProperty(navigator, 'productSub', {
        get: () => '20030107',
        configurable: true,
      });

      // === WebGL Vendor/Renderer Override ===
      try {
        const getParameterProto = WebGLRenderingContext.prototype.getParameter;
        WebGLRenderingContext.prototype.getParameter = function(parameter: number) {
          // UNMASKED_VENDOR_WEBGL
          if (parameter === 37445) {
            return vendor || 'Intel Inc.';
          }
          // UNMASKED_RENDERER_WEBGL
          if (parameter === 37446) {
            return renderer || 'Intel(R) Iris(R) Plus Graphics 640';
          }
          return getParameterProto.call(this, parameter);
        };

        // Also override for WebGL2
        if (typeof WebGL2RenderingContext !== 'undefined') {
          const getParameter2Proto = WebGL2RenderingContext.prototype.getParameter;
          WebGL2RenderingContext.prototype.getParameter = function(parameter: number) {
            if (parameter === 37445) {
              return vendor || 'Intel Inc.';
            }
            if (parameter === 37446) {
              return renderer || 'Intel(R) Iris(R) Plus Graphics 640';
            }
            return getParameter2Proto.call(this, parameter);
          };
        }
      } catch (e) {
        // Ignore WebGL overrides if unavailable
      }

      // === Permissions API Mock ===
      const originalQuery = window.navigator.permissions.query;
      (window.navigator.permissions.query as any) = (parameters: any) => {
        if (parameters.name === 'notifications') {
          return Promise.resolve({ state: 'denied', onchange: null } as PermissionStatus);
        }
        if (parameters.name === 'geolocation') {
          return Promise.resolve({ state: 'prompt', onchange: null } as PermissionStatus);
        }
        if (parameters.name === 'clipboard-read' || parameters.name === 'clipboard-write') {
          return Promise.resolve({ state: 'prompt', onchange: null } as PermissionStatus);
        }
        return originalQuery.call(window.navigator.permissions, parameters);
      };

      // === Network Information API ===
      if (!(navigator as any).connection) {
        Object.defineProperty(navigator, 'connection', {
          get: () => ({
            downlink: 10 + Math.random() * 90,
            effectiveType: '4g',
            rtt: 50 + Math.floor(Math.random() * 100),
            saveData: false,
            onchange: null,
            addEventListener: () => {},
            removeEventListener: () => {},
            dispatchEvent: () => true,
          }),
          configurable: true,
        });
      }

      // === Screen Properties ===
      Object.defineProperty(screen, 'width', { 
        get: () => screenWidth,
        configurable: true,
      });
      Object.defineProperty(screen, 'height', { 
        get: () => screenHeight,
        configurable: true,
      });
      Object.defineProperty(screen, 'availWidth', { 
        get: () => screenWidth,
        configurable: true,
      });
      Object.defineProperty(screen, 'availHeight', { 
        get: () => screenHeight - 40, // Account for taskbar
        configurable: true,
      });
      Object.defineProperty(screen, 'colorDepth', { 
        get: () => 24,
        configurable: true,
      });
      Object.defineProperty(screen, 'pixelDepth', { 
        get: () => 24,
        configurable: true,
      });

      // === Window Properties ===
      Object.defineProperty(window, 'outerWidth', { 
        get: () => window.innerWidth,
        configurable: true,
      });
      Object.defineProperty(window, 'outerHeight', { 
        get: () => window.innerHeight + 85, // Browser chrome
        configurable: true,
      });
      Object.defineProperty(window, 'screenX', { 
        get: () => 0,
        configurable: true,
      });
      Object.defineProperty(window, 'screenY', { 
        get: () => 0,
        configurable: true,
      });

      // === History Length ===
      Object.defineProperty(history, 'length', {
        get: () => Math.floor(Math.random() * 5) + 1,
        configurable: true,
      });

      // === iframe Detection Prevention ===
      try {
        Object.defineProperty(HTMLIFrameElement.prototype, 'contentWindow', {
          get: function() {
            return this._contentWindow || null;
          },
          configurable: true,
        });
      } catch (e) {
        // Ignore if not possible
      }

      // === Console Modification Detection ===
      const originalConsole = window.console;
      window.console = {
        ...originalConsole,
        debug: originalConsole.debug.bind(originalConsole),
        log: originalConsole.log.bind(originalConsole),
        warn: originalConsole.warn.bind(originalConsole),
        error: originalConsole.error.bind(originalConsole),
        info: originalConsole.info.bind(originalConsole),
      };

      // === Error Stack Trace Cleaning ===
      const originalError = Error;
      (window as any).Error = function(...args: any[]) {
        const error = new originalError(...args);
        if (error.stack) {
          // Remove puppeteer/playwright traces from stack
          error.stack = error.stack
            .split('\n')
            .filter((line: string) => !line.includes('puppeteer') && !line.includes('playwright'))
            .join('\n');
        }
        return error;
      };
      (window as any).Error.prototype = originalError.prototype;

      // === Performance Timing ===
      if (window.performance && window.performance.timing) {
        const timing = window.performance.timing;
        const now = Date.now();
        
        Object.defineProperty(window.performance, 'timing', {
          get: () => ({
            ...timing,
            navigationStart: now - Math.floor(Math.random() * 1000),
            unloadEventStart: 0,
            unloadEventEnd: 0,
            redirectStart: 0,
            redirectEnd: 0,
            fetchStart: now - Math.floor(Math.random() * 800),
            domainLookupStart: now - Math.floor(Math.random() * 700),
            domainLookupEnd: now - Math.floor(Math.random() * 600),
            connectStart: now - Math.floor(Math.random() * 500),
            connectEnd: now - Math.floor(Math.random() * 400),
            secureConnectionStart: now - Math.floor(Math.random() * 350),
            requestStart: now - Math.floor(Math.random() * 300),
            responseStart: now - Math.floor(Math.random() * 200),
            responseEnd: now - Math.floor(Math.random() * 100),
            domLoading: now - Math.floor(Math.random() * 80),
            domInteractive: now - Math.floor(Math.random() * 50),
            domContentLoadedEventStart: now - Math.floor(Math.random() * 30),
            domContentLoadedEventEnd: now - Math.floor(Math.random() * 20),
            domComplete: now - Math.floor(Math.random() * 10),
            loadEventStart: now - Math.floor(Math.random() * 5),
            loadEventEnd: now,
          }),
          configurable: true,
        });
      }

      // === Automation Flags ===
      // Remove any automation-related properties
      const automationProps = [
        '__webdriver_evaluate',
        '__selenium_evaluate', 
        '__webdriver_script_function',
        '__webdriver_script_func',
        '__webdriver_script_fn',
        '__fxdriver_evaluate',
        '__driver_unwrapped',
        '__webdriver_unwrapped',
        '__driver_evaluate',
        '__selenium_unwrapped',
        '__fxdriver_unwrapped',
        '_Selenium_IDE_Recorder',
        '_selenium',
        'calledSelenium',
        '$cdc_asdjflasutopfhvcZLmcfl_',
        '$chrome_asyncScriptInfo',
        '__$webdriverAsyncExecutor',
        'webdriver',
        '__webdriverFunc',
        'domAutomation',
        'domAutomationController',
      ];

      for (const prop of automationProps) {
        if (prop in window) {
          try {
            delete (window as any)[prop];
          } catch (e) {
            // Ignore deletion errors
          }
        }
        if (prop in document) {
          try {
            delete (document as any)[prop];
          } catch (e) {
            // Ignore deletion errors
          }
        }
      }

      // === Document Properties ===
      Object.defineProperty(document, 'hidden', {
        get: () => false,
        configurable: true,
      });
      
      Object.defineProperty(document, 'visibilityState', {
        get: () => 'visible',
        configurable: true,
      });
    },
    {
      ...options,
      vendor: options.vendor || webglConfig.vendor,
      renderer: options.renderer || webglConfig.renderer,
      screenWidth: screenRes.width,
      screenHeight: screenRes.height,
    },
  );
}

/**
 * Additional runtime stealth measures applied after page load
 */
export async function applyRuntimeStealth(page: Page) {
  await page.evaluate(() => {
    // Ensure webdriver is still undefined after any framework initializations
    Object.defineProperty(navigator, 'webdriver', {
      get: () => undefined,
      configurable: true,
    });

    // Remove any dynamically added automation properties
    const checkInterval = setInterval(() => {
      if ((navigator as any).webdriver !== undefined) {
        Object.defineProperty(navigator, 'webdriver', {
          get: () => undefined,
          configurable: true,
        });
      }
    }, 100);

    // Clear after 5 seconds
    setTimeout(() => clearInterval(checkInterval), 5000);
  });
}
