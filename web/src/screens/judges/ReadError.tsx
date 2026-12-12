import { RefreshCw } from 'lucide-react';
import { Button, Notice } from '../../ui';

export const ReadError = ({ what, error, onRetry }: { what: string; error: string; onRetry: () => void }) => <Notice tone="fail" title={`${what} could not be read.`} actions={<Button size="sm" icon={RefreshCw} onClick={onRetry}>Try again</Button>}>{error}</Notice>;
