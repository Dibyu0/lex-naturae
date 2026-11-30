import 'katex/dist/katex.min.css';
import './styles.css';
import { App } from './core/host';
import { LABS } from './registry';

new App(document.getElementById('app')!, LABS);
